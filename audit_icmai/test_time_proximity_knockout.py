"""
Test-time proximity bias knockout check on the 28,139 held-out validation samples.
1. Loads models/model.pth, inspects keys and attention.sigma, sets attention.sigma = 1e6,
   and saves audit_icmai/model_nobias.pth.
2. Evaluates audit_icmai/model_nobias.pth on the exact 28,139 held-out validation split.
3. Compares 300-sign accuracy, 301-class accuracy, macro F1, reject metrics, per-domain
   accuracy, and sample-level prediction flips against the baseline model.
"""
import os
import sys
import json
import time
from collections import defaultdict

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

sys.path.insert(0, os.getcwd())
from src.core.config import get_config
from src.preprocessing.dataset import ISLDataset
from src.training.train import _disjoint_stratified_split, _sample_label
from src.training.model import SignLanguageGRU


def main():
    t0 = time.time()
    cfg = get_config()
    device = torch.device("cpu")
    torch.set_num_threads(cfg.hardware.num_threads)

    # 1. Create knockout checkpoint: audit_icmai/model_nobias.pth
    orig_ckpt_path = "models/model.pth"
    nobias_ckpt_path = "audit_icmai/model_nobias.pth"

    ck = torch.load(orig_ckpt_path, map_location="cpu", weights_only=False)
    print("Checkpoint keys:", list(ck.keys()))
    sd = ck.get("model_state_dict", ck)
    orig_sigma = float(sd["attention.sigma"].item())
    print(f"Original attention.sigma: {sd['attention.sigma']} (float: {orig_sigma:.6f})")
    temps = [float(sd[f"attention.temperatures.{i}"].item()) for i in range(4) if f"attention.temperatures.{i}" in sd]
    print(f"Learned head temperatures: {[round(t, 4) for t in temps]}")

    sd["attention.sigma"] = torch.tensor(1e6, dtype=sd["attention.sigma"].dtype)
    os.makedirs("audit_icmai", exist_ok=True)
    torch.save(ck, nobias_ckpt_path)
    print(f"Saved knockout checkpoint to {nobias_ckpt_path} with attention.sigma = {sd['attention.sigma'].item():.1f}")

    # Reload from saved file to verify clean round-trip
    ck_nb = torch.load(nobias_ckpt_path, map_location=device, weights_only=False)
    sd_nb = ck_nb.get("model_state_dict", ck_nb)
    model_nc = ck_nb.get("num_classes", 301)

    has_domain_in_ckpt = any(k.startswith("domain_classifier") for k in sd_nb.keys())
    dom_out = sd_nb["domain_classifier.3.bias"].shape[0] if has_domain_in_ckpt else 0
    model_nb = SignLanguageGRU(num_classes=model_nc, num_domains=dom_out).to(device)
    model_nb.load_state_dict(sd_nb, strict=True)
    model_nb.eval()
    print(f"Verified loaded model_nb.attention.sigma = {float(model_nb.attention.sigma.item())}")
    print(f"HybridAttention: num_heads={model_nb.attention.num_heads}, "
          f"num_standard_heads={model_nb.attention.num_standard_heads}, "
          f"num_proximity_heads={model_nb.attention.num_proximity_heads}")

    # 2. Build exact held-out dataset split (28,139 samples)
    neg_root = os.path.join(os.path.dirname(cfg.paths.processed_dir), "processed_negatives")
    ds = ISLDataset(augment=False, oversample=False, neg_root=neg_root)
    classes = list(ds.classes)
    num_classes = len(classes)
    reject_idx = ds.class_to_idx.get("__reject__", -1)
    idx_to_domain = {v: k for k, v in ds.domain_to_idx.items()}

    labels = np.array([_sample_label(s) for s in ds.samples], dtype=np.int64)
    train_idx, val_idx = _disjoint_stratified_split(
        ds.samples, labels, cfg.training.val_split, cfg.training.random_seed
    )
    print(f"Held-out val split size: {len(val_idx)} (train={len(train_idx)}, seed={cfg.training.random_seed})")

    val_loader = DataLoader(Subset(ds, val_idx.tolist()), batch_size=128, shuffle=False, num_workers=0)

    y_true_list = []
    logits_nb_list = []
    prox_stats_min, prox_stats_max, prox_stats_sum, prox_stats_sq, prox_count = float("inf"), float("-inf"), 0.0, 0.0, 0

    print(f"Evaluating {nobias_ckpt_path} on {len(val_idx)} held-out samples...", flush=True)
    t_eval = time.time()
    with torch.no_grad():
        for seqs, prox, lbls, _, _ in val_loader:
            out = model_nb(seqs, proximity=prox)
            logits = out["sign_logits"] if isinstance(out, dict) else out
            logits_nb_list.append(logits.numpy())
            y_true_list.append(lbls.numpy())

            p_np = prox.numpy().astype(np.float64)
            prox_stats_min = min(prox_stats_min, float(p_np.min()))
            prox_stats_max = max(prox_stats_max, float(p_np.max()))
            prox_stats_sum += float(p_np.sum())
            prox_stats_sq += float((p_np ** 2).sum())
            prox_count += int(p_np.size)

    eval_sec = time.time() - t_eval
    print(f"Evaluation completed in {eval_sec:.2f}s")

    y_true = np.concatenate(y_true_list)
    logits_nb = np.concatenate(logits_nb_list, axis=0)
    probs_nb = torch.softmax(torch.from_numpy(logits_nb), dim=1).numpy()
    y_pred_nb = logits_nb.argmax(axis=1)

    # 3. Compute 301-class and 300-sign metrics
    overall_acc = float(accuracy_score(y_true, y_pred_nb))
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred_nb, labels=np.arange(num_classes), average="macro", zero_division=0
    )
    weighted_f1 = float(precision_recall_fscore_support(
        y_true, y_pred_nb, labels=np.arange(num_classes), average="weighted", zero_division=0
    )[2])

    sign_mask = (y_true != reject_idx)
    signs_only_acc = float(accuracy_score(y_true[sign_mask], y_pred_nb[sign_mask]))
    signs_macro_p, signs_macro_r, signs_macro_f1, _ = precision_recall_fscore_support(
        y_true[sign_mask], y_pred_nb[sign_mask], labels=np.arange(300), average="macro", zero_division=0
    )

    tp_rej = int(np.sum((y_true == reject_idx) & (y_pred_nb == reject_idx)))
    fp_rej = int(np.sum((y_true != reject_idx) & (y_pred_nb == reject_idx)))
    fn_rej = int(np.sum((y_true == reject_idx) & (y_pred_nb != reject_idx)))
    rej_prec = float(tp_rej / (tp_rej + fp_rej)) if (tp_rej + fp_rej) > 0 else 0.0
    rej_rec = float(tp_rej / (tp_rej + fn_rej)) if (tp_rej + fn_rej) > 0 else 0.0
    rej_f1 = float(2 * rej_prec * rej_rec / (rej_prec + rej_rec)) if (rej_prec + rej_rec) > 0 else 0.0

    # Per-domain breakdown
    domain_stats = defaultdict(lambda: {"total": 0, "correct": 0, "signs_total": 0, "signs_correct": 0, "reject_total": 0, "reject_correct": 0})
    for pos, orig_idx in enumerate(val_idx):
        s = ds.samples[int(orig_idx)]
        d_str = idx_to_domain.get(s[3], "unknown")
        if s[1] == reject_idx:
            fname = os.path.basename(s[0])
            if fname.startswith("webcam"):
                d_str = "webcam"
            elif fname.startswith("MVI"):
                d_str = "MVI"
            elif fname.startswith("cvae"):
                d_str = "cvae"
            else:
                d_str = "unknown"
        is_corr = int(y_true[pos] == y_pred_nb[pos])
        domain_stats[d_str]["total"] += 1
        domain_stats[d_str]["correct"] += is_corr
        if s[1] == reject_idx:
            domain_stats[d_str]["reject_total"] += 1
            domain_stats[d_str]["reject_correct"] += is_corr
        else:
            domain_stats[d_str]["signs_total"] += 1
            domain_stats[d_str]["signs_correct"] += is_corr

    per_domain = {}
    for d, st in sorted(domain_stats.items()):
        per_domain[d] = {
            **st,
            "overall_acc_pct": round(100.0 * st["correct"] / st["total"], 2) if st["total"] else 0.0,
            "signs_acc_pct": round(100.0 * st["signs_correct"] / st["signs_total"], 2) if st["signs_total"] else None,
            "reject_acc_pct": round(100.0 * st["reject_correct"] / st["reject_total"], 2) if st["reject_total"] else None,
        }

    # 4. Compare directly with saved baseline logits (audit_icmai/val_pt_logits.npy) if present
    comparison = {}
    base_logits_path = "audit_icmai/val_pt_logits.npy"
    if os.path.exists(base_logits_path):
        logits_base = np.load(base_logits_path)
        y_pred_base = logits_base.argmax(axis=1)
        base_acc_301 = float(accuracy_score(y_true, y_pred_base))
        base_acc_300 = float(accuracy_score(y_true[sign_mask], y_pred_base[sign_mask]))
        _, _, base_mf1_301, _ = precision_recall_fscore_support(
            y_true, y_pred_base, labels=np.arange(num_classes), average="macro", zero_division=0
        )
        _, _, base_mf1_300, _ = precision_recall_fscore_support(
            y_true[sign_mask], y_pred_base[sign_mask], labels=np.arange(300), average="macro", zero_division=0
        )

        abs_diff = np.abs(logits_nb - logits_base)
        flips_all = int(np.sum(y_pred_nb != y_pred_base))
        flips_signs = int(np.sum(y_pred_nb[sign_mask] != y_pred_base[sign_mask]))
        base_corr = (y_pred_base == y_true)
        nb_corr = (y_pred_nb == y_true)
        lost_correct_all = int(np.sum(base_corr & (~nb_corr)))
        gained_correct_all = int(np.sum((~base_corr) & nb_corr))
        lost_correct_signs = int(np.sum(base_corr[sign_mask] & (~nb_corr[sign_mask])))
        gained_correct_signs = int(np.sum((~base_corr[sign_mask]) & nb_corr[sign_mask]))

        prox_mean = prox_stats_sum / prox_count
        prox_rms = float(np.sqrt(prox_stats_sq / prox_count))
        mean_log_bias_orig = -(prox_stats_sq / prox_count) / (2.0 * (orig_sigma ** 2))
        max_log_bias_orig = -(prox_stats_max ** 2) / (2.0 * (orig_sigma ** 2))

        comparison = {
            "baseline_acc_301_exact": base_acc_301,
            "baseline_acc_301_pct": round(base_acc_301 * 100.0, 4),
            "knockout_acc_301_exact": overall_acc,
            "knockout_acc_301_pct": round(overall_acc * 100.0, 4),
            "delta_acc_301_pp": round((overall_acc - base_acc_301) * 100.0, 4),
            "baseline_acc_300_signs_exact": base_acc_300,
            "baseline_acc_300_signs_pct": round(base_acc_300 * 100.0, 4),
            "knockout_acc_300_signs_exact": signs_only_acc,
            "knockout_acc_300_signs_pct": round(signs_only_acc * 100.0, 4),
            "delta_acc_300_signs_pp": round((signs_only_acc - base_acc_300) * 100.0, 4),
            "baseline_macro_f1_301_pct": round(float(base_mf1_301) * 100.0, 4),
            "knockout_macro_f1_301_pct": round(float(macro_f1) * 100.0, 4),
            "delta_macro_f1_301_pp": round((float(macro_f1) - float(base_mf1_301)) * 100.0, 4),
            "baseline_macro_f1_300_pct": round(float(base_mf1_300) * 100.0, 4),
            "knockout_macro_f1_300_pct": round(float(signs_macro_f1) * 100.0, 4),
            "delta_macro_f1_300_pp": round((float(signs_macro_f1) - float(base_mf1_300)) * 100.0, 4),
            "max_abs_logit_diff": float(abs_diff.max()),
            "mean_abs_logit_diff": float(abs_diff.mean()),
            "predictions_flipped_301": flips_all,
            "predictions_flipped_300_signs": flips_signs,
            "correct_to_wrong_301": lost_correct_all,
            "wrong_to_correct_301": gained_correct_all,
            "correct_to_wrong_300_signs": lost_correct_signs,
            "wrong_to_correct_300_signs": gained_correct_signs,
            "val_proximity_stats": {
                "min": prox_stats_min,
                "max": prox_stats_max,
                "mean": prox_mean,
                "rms": prox_rms,
                "orig_sigma": orig_sigma,
                "orig_mean_gaussian_log_bias": float(mean_log_bias_orig),
                "orig_max_magnitude_gaussian_log_bias": float(max_log_bias_orig),
            },
        }

    results = {
        "experiment": "test_time_proximity_bias_knockout",
        "checkpoint_source": orig_ckpt_path,
        "checkpoint_knockout": nobias_ckpt_path,
        "original_sigma": orig_sigma,
        "knockout_sigma": 1e6,
        "learned_temperatures": temps,
        "eval_wall_time_sec": round(eval_sec, 2),
        "total_wall_time_sec": round(time.time() - t0, 2),
        "knockout_metrics": {
            "val_total": int(len(y_true)),
            "val_valid_signs": int(sign_mask.sum()),
            "val_reject": int((~sign_mask).sum()),
            "overall_acc_301_pct": round(overall_acc * 100.0, 2),
            "overall_acc_301_4dp_pct": round(overall_acc * 100.0, 4),
            "overall_correct_301": int(np.sum(y_true == y_pred_nb)),
            "signs_only_acc_300_pct": round(signs_only_acc * 100.0, 2),
            "signs_only_acc_300_4dp_pct": round(signs_only_acc * 100.0, 4),
            "signs_only_correct_300": int(np.sum(y_true[sign_mask] == y_pred_nb[sign_mask])),
            "macro_precision_301_pct": round(float(macro_p) * 100.0, 2),
            "macro_recall_301_pct": round(float(macro_r) * 100.0, 2),
            "macro_f1_301_pct": round(float(macro_f1) * 100.0, 2),
            "weighted_f1_301_pct": round(weighted_f1 * 100.0, 2),
            "signs_macro_f1_300_pct": round(float(signs_macro_f1) * 100.0, 2),
            "reject_precision_pct": round(rej_prec * 100.0, 2),
            "reject_recall_pct": round(rej_rec * 100.0, 2),
            "reject_f1_pct": round(rej_f1 * 100.0, 2),
            "reject_tp": tp_rej,
            "reject_fp": fp_rej,
            "reject_fn": fn_rej,
        },
        "comparison_vs_baseline": comparison,
        "per_domain_knockout": per_domain,
    }

    out_json = "audit_icmai/proximity_knockout_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n=== SUMMARY ===")
    print(json.dumps({
        "knockout_metrics": results["knockout_metrics"],
        "comparison_vs_baseline": results["comparison_vs_baseline"],
    }, indent=2))
    print(f"Saved full results to {out_json}")


if __name__ == "__main__":
    main()
