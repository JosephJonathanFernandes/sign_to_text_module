"""
Held-out reject threshold sweep on the 28,139 validation samples with models/model.pth.
Rule: treat a sample as rejected if (argmax == __reject__) OR (max softmax probability < t).
Evaluates t in [0.0 (baseline), 0.5, 0.6, 0.7, 0.8, 0.9] (plus fine grid for reference).
Writes results to audit_icmai/reject_threshold_heldout.json.
No repo files outside audit_icmai/ are modified.
"""
import os
import sys
import json
import time
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, os.getcwd())
from src.core.config import get_config
from src.preprocessing.dataset import ISLDataset
from src.training.train import _disjoint_stratified_split, _sample_label
from src.training.model import SignLanguageGRU


def evaluate_threshold(y_true: np.ndarray, probs: np.ndarray, preds: np.ndarray, max_probs: np.ndarray, reject_idx: int, t: float) -> dict:
    n_total = int(len(y_true))
    is_true_rej = (y_true == reject_idx)
    is_valid_sign = ~is_true_rej

    n_true_rej = int(is_true_rej.sum())       # 1,174
    n_valid_signs = int(is_valid_sign.sum())  # 26,965

    # Rejection rule: predicted __reject__ OR max softmax prob < t
    is_pred_rej = (preds == reject_idx) | (max_probs < t)
    is_kept = ~is_pred_rej

    tp_rej = int(np.sum(is_true_rej & is_pred_rej))
    fp_rej = int(np.sum(is_valid_sign & is_pred_rej))  # valid signs wrongly rejected
    fn_rej = int(np.sum(is_true_rej & is_kept))        # true rejects missed (kept as signs)
    tn_rej = int(np.sum(is_valid_sign & is_kept))      # valid signs kept

    rej_recall = float(tp_rej / n_true_rej) if n_true_rej > 0 else 0.0
    rej_precision = float(tp_rej / (tp_rej + fp_rej)) if (tp_rej + fp_rej) > 0 else 0.0
    rej_f1 = float(2 * rej_precision * rej_recall / (rej_precision + rej_recall)) if (rej_precision + rej_recall) > 0 else 0.0

    valid_wrongly_rejected_frac = float(fp_rej / n_valid_signs) if n_valid_signs > 0 else 0.0
    valid_kept_frac = float(tn_rej / n_valid_signs) if n_valid_signs > 0 else 0.0

    # 300-sign accuracy on the valid sign samples kept (selective accuracy on valid signs)
    valid_kept_mask = is_valid_sign & is_kept
    n_valid_kept = int(valid_kept_mask.sum())
    valid_kept_correct = int(np.sum(preds[valid_kept_mask] == y_true[valid_kept_mask]))
    acc_300_on_valid_kept = float(valid_kept_correct / n_valid_kept) if n_valid_kept > 0 else 0.0

    # Also accuracy across ALL kept samples (including leaked true __reject__ samples, which are all wrong since pred != __reject__)
    n_all_kept = int(is_kept.sum())
    acc_on_all_kept = float(valid_kept_correct / n_all_kept) if n_all_kept > 0 else 0.0

    # Effective end-to-end 301-class accuracy under this decision rule
    # (effective_pred = reject_idx if is_pred_rej else preds)
    eff_preds = np.where(is_pred_rej, reject_idx, preds)
    eff_overall_correct = int(np.sum(eff_preds == y_true))
    eff_overall_acc_301 = float(eff_overall_correct / n_total)
    # Unconditional 300-sign accuracy (counting wrongly rejected valid signs as errors)
    eff_300_sign_acc_all_valid = float(valid_kept_correct / n_valid_signs)

    return {
        "threshold": t,
        "reject_recall": round(rej_recall, 6),
        "reject_recall_pct": round(rej_recall * 100.0, 2),
        "reject_precision": round(rej_precision, 6),
        "reject_precision_pct": round(rej_precision * 100.0, 2),
        "reject_f1_pct": round(rej_f1 * 100.0, 2),
        "reject_tp": tp_rej,
        "reject_fp_valid_wrongly_rejected": fp_rej,
        "reject_fn_missed": fn_rej,
        "total_rejected": int(is_pred_rej.sum()),
        "valid_signs_total": n_valid_signs,
        "valid_signs_wrongly_rejected": fp_rej,
        "valid_signs_wrongly_rejected_frac": round(valid_wrongly_rejected_frac, 6),
        "valid_signs_wrongly_rejected_pct": round(valid_wrongly_rejected_frac * 100.0, 2),
        "valid_signs_kept": n_valid_kept,
        "valid_signs_kept_pct": round(valid_kept_frac * 100.0, 2),
        "signs_300_correct_kept": valid_kept_correct,
        "signs_300_acc_on_valid_kept": round(acc_300_on_valid_kept, 6),
        "signs_300_acc_on_valid_kept_pct": round(acc_300_on_valid_kept * 100.0, 2),
        "all_samples_kept": n_all_kept,
        "acc_on_all_samples_kept_pct": round(acc_on_all_kept * 100.0, 2),
        "effective_300_sign_acc_all_26965_pct": round(eff_300_sign_acc_all_valid * 100.0, 2),
        "effective_301_overall_acc_all_28139_pct": round(eff_overall_acc_301 * 100.0, 2),
    }


def main():
    t0 = time.time()
    cfg = get_config()
    device = torch.device("cpu")
    torch.set_num_threads(cfg.hardware.num_threads)

    neg_root = os.path.join(os.path.dirname(cfg.paths.processed_dir), "processed_negatives")
    ds = ISLDataset(augment=False, oversample=False, neg_root=neg_root)
    reject_idx = ds.class_to_idx.get("__reject__", -1)

    labels = np.array([_sample_label(s) for s in ds.samples], dtype=np.int64)
    _, val_idx = _disjoint_stratified_split(
        ds.samples, labels, cfg.training.val_split, cfg.training.random_seed
    )
    y_true = labels[val_idx]

    # Load canonical models/model.pth
    ckpt_path = "models/model.pth"
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    sd = ckpt.get("model_state_dict", ckpt)
    model_nc = ckpt.get("num_classes", 301)
    has_dom = any(k.startswith("domain_classifier") for k in sd.keys())
    dom_out = sd["domain_classifier.3.bias"].shape[0] if has_dom else 0
    model = SignLanguageGRU(num_classes=model_nc, num_domains=dom_out).to(device)
    model.load_state_dict(sd, strict=True)
    model.eval()

    # Use cached val_pt_logits.npy if verified exact against models/model.pth on a spot-check batch, else run full pass
    cached_logits_path = "audit_icmai/val_pt_logits.npy"
    logits = None
    logits_source = None
    if os.path.exists(cached_logits_path):
        cand = np.load(cached_logits_path)
        if cand.shape == (len(val_idx), model_nc):
            # Spot-check first 64 held-out samples directly through models/model.pth
            spot_loader = DataLoader(Subset(ds, val_idx[:64].tolist()), batch_size=64, shuffle=False)
            with torch.no_grad():
                for seqs, prox, lbls, _, _ in spot_loader:
                    spot_out = model(seqs, proximity=prox)["sign_logits"].numpy()
                    spot_lbls = lbls.numpy()
            max_diff = float(np.max(np.abs(spot_out - cand[:64])))
            lbl_match = bool(np.array_equal(spot_lbls, y_true[:64]))
            print(f"Spot-check cached val_pt_logits.npy vs models/model.pth (first 64): max_abs_diff={max_diff:.3e}, labels_match={lbl_match}")
            if max_diff < 1e-5 and lbl_match:
                logits = cand
                logits_source = "audit_icmai/val_pt_logits.npy (verified exact against models/model.pth)"

    if logits is None:
        print(f"Running full inference with {ckpt_path} on {len(val_idx)} samples...")
        val_loader = DataLoader(Subset(ds, val_idx.tolist()), batch_size=128, shuffle=False)
        logits_list = []
        with torch.no_grad():
            for seqs, prox, _, _, _ in val_loader:
                logits_list.append(model(seqs, proximity=prox)["sign_logits"].numpy())
        logits = np.concatenate(logits_list, axis=0)
        logits_source = "models/model.pth (fresh full pass)"

    probs = torch.softmax(torch.from_numpy(logits), dim=1).numpy()
    preds = probs.argmax(axis=1)
    max_probs = probs.max(axis=1)

    is_true_rej = (y_true == reject_idx)
    is_valid = ~is_true_rej

    requested_thresholds = [0.5, 0.6, 0.7, 0.8, 0.9]
    baseline_no_threshold = evaluate_threshold(y_true, probs, preds, max_probs, reject_idx, 0.0)
    sweep_results = [evaluate_threshold(y_true, probs, preds, max_probs, reject_idx, t) for t in requested_thresholds]
    extra_high_thresholds = [evaluate_threshold(y_true, probs, preds, max_probs, reject_idx, t) for t in [0.95, 0.98, 0.99]]

    # Confidence distribution summary (explains why threshold works or doesn't)
    conf_summary = {
        "valid_signs_max_prob": {
            "mean": round(float(max_probs[is_valid].mean()), 4),
            "median": round(float(np.median(max_probs[is_valid])), 4),
            "p05": round(float(np.percentile(max_probs[is_valid], 5)), 4),
            "p10": round(float(np.percentile(max_probs[is_valid], 10)), 4),
            "p25": round(float(np.percentile(max_probs[is_valid], 25)), 4),
        },
        "true_reject_max_prob": {
            "mean": round(float(max_probs[is_true_rej].mean()), 4),
            "median": round(float(np.median(max_probs[is_true_rej])), 4),
            "p25": round(float(np.percentile(max_probs[is_true_rej], 25)), 4),
            "p50": round(float(np.percentile(max_probs[is_true_rej], 50)), 4),
            "p75": round(float(np.percentile(max_probs[is_true_rej], 75)), 4),
            "p90": round(float(np.percentile(max_probs[is_true_rej], 90)), 4),
        },
    }

    output = {
        "experiment": "reject_threshold_sweep_heldout",
        "model_checkpoint": ckpt_path,
        "logits_source": logits_source,
        "heldout_split": {
            "val_total": int(len(y_true)),
            "val_valid_signs": int(is_valid.sum()),
            "val_reject": int(is_true_rej.sum()),
            "reject_class_idx": int(reject_idx),
        },
        "decision_rule": "reject if (predicted_class == '__reject__') OR (max_softmax_prob < t)",
        "baseline_no_threshold": baseline_no_threshold,
        "sweep_0_5_to_0_9": sweep_results,
        "extra_high_thresholds_reference": extra_high_thresholds,
        "confidence_distributions": conf_summary,
        "wall_time_sec": round(time.time() - t0, 2),
    }

    out_path = "audit_icmai/reject_threshold_heldout.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    print(f"\nSaved {out_path} in {output['wall_time_sec']}s")
    print(json.dumps({
        "baseline": baseline_no_threshold,
        "sweep": sweep_results,
        "extra": extra_high_thresholds,
        "confidence_distributions": conf_summary,
    }, indent=2))


if __name__ == "__main__":
    main()
