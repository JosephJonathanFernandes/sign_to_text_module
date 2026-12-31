"""
Evaluate models/model.pth, audit_icmai/dann_finetune/nodann_best.pth, and
audit_icmai/dann_finetune/dann_best.pth on:
  (a) all 28,139 held-out samples (seed=42, val_split=0.30);
  (b) stem-disjoint held-out subset from task_a_leakage_controlled.py (strip _aug/_merge/_mrg
      and splice tags via strip_to_root_clip_id, lines 38-66, 219-316; also reports literal
      _aug/_merge/_mrg-only subset as supplementary);
  (c) max same-class 5,060-D cosine similarity < 0.90 subset (task_a_leakage_controlled.py:158-207).
Reports: reject recall, reject precision, 300-sign accuracy, 301-class accuracy, per-category
reject recall for all 23 reject categories on (b), and confidence-threshold sweep (t=0.5, 0.7)
on the fine-tuned models (plus baseline reference) including valid signs wrongly rejected.
Writes audit_icmai/reject_finetune_check.json. Zero edits outside audit_icmai/.
"""
import os
import sys
import json
import time
import hashlib
from collections import defaultdict

import h5py
import numpy as np
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

sys.path.insert(0, os.getcwd())
from src.core.config import get_config
from src.preprocessing.dataset import ISLDataset
from src.training.train import _disjoint_stratified_split, _sample_label
from src.training.model import SignLanguageGRU
from audit_icmai.task_a_leakage_controlled import strip_aug_merge_tags, strip_to_root_clip_id


def compute_subset_metrics(y_true: np.ndarray, y_pred: np.ndarray, reject_idx: int) -> dict:
    n = int(len(y_true))
    acc_301 = float(accuracy_score(y_true, y_pred)) if n > 0 else 0.0
    _, _, mf1_301, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=np.arange(301), average="macro", zero_division=0
    )

    sign_mask = (y_true != reject_idx)
    n_signs = int(sign_mask.sum())
    n_rej = int((~sign_mask).sum())

    if n_signs > 0:
        acc_300 = float(accuracy_score(y_true[sign_mask], y_pred[sign_mask]))
        _, _, mf1_300, _ = precision_recall_fscore_support(
            y_true[sign_mask], y_pred[sign_mask], labels=np.arange(300), average="macro", zero_division=0
        )
        signs_correct = int(np.sum(y_true[sign_mask] == y_pred[sign_mask]))
    else:
        acc_300, mf1_300, signs_correct = 0.0, 0.0, 0

    tp = int(np.sum((y_true == reject_idx) & (y_pred == reject_idx)))
    fp = int(np.sum((y_true != reject_idx) & (y_pred == reject_idx)))
    fn = int(np.sum((y_true == reject_idx) & (y_pred != reject_idx)))

    rej_rec = float(tp / n_rej) if n_rej > 0 else 0.0
    rej_prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    rej_f1 = float(2 * rej_prec * rej_rec / (rej_prec + rej_rec)) if (rej_prec + rej_rec) > 0 else 0.0

    return {
        "n_total": n,
        "n_signs": n_signs,
        "n_reject": n_rej,
        "correct_301": int(np.sum(y_true == y_pred)),
        "acc_301_pct": round(acc_301 * 100.0, 2),
        "macro_f1_301_pct": round(float(mf1_301) * 100.0, 2),
        "correct_300_signs": signs_correct,
        "acc_300_signs_pct": round(acc_300 * 100.0, 2),
        "macro_f1_300_signs_pct": round(float(mf1_300) * 100.0, 2),
        "reject_tp": tp,
        "reject_fp": fp,
        "reject_fn": fn,
        "reject_recall_pct": round(rej_rec * 100.0, 2),
        "reject_precision_pct": round(rej_prec * 100.0, 2),
        "reject_f1_pct": round(rej_f1 * 100.0, 2),
        "tag": "MEASURED",
    }


def compute_threshold_sweep(y_true: np.ndarray, probs: np.ndarray, reject_idx: int, thresholds=(0.5, 0.7)) -> dict:
    preds = np.argmax(probs, axis=1)
    max_probs = np.max(probs, axis=1)
    is_true_rej = (y_true == reject_idx)
    is_valid = ~is_true_rej
    n_total = int(len(y_true))
    n_valid = int(is_valid.sum())
    n_rej = int(is_true_rej.sum())

    out = {}
    for t in thresholds:
        is_pred_rej = (preds == reject_idx) | (max_probs < t)
        is_kept = ~is_pred_rej

        tp = int(np.sum(is_true_rej & is_pred_rej))
        fp = int(np.sum(is_valid & is_pred_rej))
        fn = int(np.sum(is_true_rej & is_kept))
        valid_kept = int(np.sum(is_valid & is_kept))
        valid_kept_correct = int(np.sum((preds == y_true) & is_valid & is_kept))

        rej_rec = float(tp / n_rej) if n_rej > 0 else 0.0
        rej_prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        rej_f1 = float(2 * rej_prec * rej_rec / (rej_prec + rej_rec)) if (rej_prec + rej_rec) > 0 else 0.0
        wrongly_rej_pct = float(fp / n_valid) * 100.0 if n_valid > 0 else 0.0
        acc_300_kept = float(valid_kept_correct / valid_kept) * 100.0 if valid_kept > 0 else 0.0
        eff_301 = float((valid_kept_correct + tp) / n_total) * 100.0 if n_total > 0 else 0.0

        out[f"t_{t}"] = {
            "threshold": t,
            "n_total": n_total,
            "n_valid_signs": n_valid,
            "n_reject": n_rej,
            "reject_tp": tp,
            "reject_fp_valid_wrongly_rejected": fp,
            "reject_fn_missed": fn,
            "reject_recall_pct": round(rej_rec * 100.0, 2),
            "reject_precision_pct": round(rej_prec * 100.0, 2),
            "reject_f1_pct": round(rej_f1 * 100.0, 2),
            "valid_signs_wrongly_rejected_count": fp,
            "valid_signs_wrongly_rejected_pct": round(wrongly_rej_pct, 2),
            "valid_signs_kept_count": valid_kept,
            "acc_300_on_valid_kept_pct": round(acc_300_kept, 2),
            "effective_301_acc_pct": round(eff_301, 2),
            "tag": "MEASURED",
        }
    return out


def score_model_on_val(ckpt_path: str, num_domains: int, val_x: np.ndarray, val_prox: np.ndarray, device: torch.device, batch_size: int = 512) -> np.ndarray:
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    sd = ck.get("model_state_dict", ck)
    model = SignLanguageGRU(num_classes=ck.get("num_classes", 301), num_domains=num_domains).to(device)
    model.load_state_dict(sd, strict=True)
    model.eval()

    n = val_x.shape[0]
    logits_out = np.empty((n, 301), dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            bx = torch.from_numpy(val_x[start:end]).to(device)
            bp = torch.from_numpy(val_prox[start:end]).to(device)
            logits_out[start:end] = model(bx, proximity=bp)["sign_logits"].cpu().numpy()
    return logits_out


def main():
    t0 = time.time()
    cfg = get_config()
    device = torch.device("cpu")
    torch.set_num_threads(cfg.hardware.num_threads)

    neg_root = os.path.join(os.path.dirname(cfg.paths.processed_dir), "processed_negatives")
    ds = ISLDataset(augment=False, oversample=False, neg_root=neg_root)
    n_total = len(ds)
    n_h5 = int(ds.num_hdf5_samples)
    reject_idx = ds.class_to_idx.get("__reject__", 300)
    labels = np.array([_sample_label(s) for s in ds.samples], dtype=np.int64)
    train_idx, val_idx = _disjoint_stratified_split(
        ds.samples, labels, cfg.training.val_split, cfg.training.random_seed
    )
    y_val = labels[val_idx]

    # 1. Exact 5,060-D max same-class cosine similarity (task_a_leakage_controlled.py:158-207)
    print("Computing exact 5,060-D max same-class cosine similarity (for subset c: sim < 0.90)...", flush=True)
    t_cos = time.time()
    val_pos_map = {int(orig_i): pos for pos, orig_i in enumerate(val_idx)}
    max_cos_per_val = np.zeros(len(val_idx), dtype=np.float32)

    train_by_cls = defaultdict(list)
    val_by_cls = defaultdict(list)
    for idx in train_idx:
        train_by_cls[int(labels[idx])].append(int(idx))
    for idx in val_idx:
        val_by_cls[int(labels[idx])].append(int(idx))

    h5_f = h5py.File(ds.h5_path, "r")
    h5_feats = h5_f["features"]

    for c_idx in range(300):
        v_list = val_by_cls[c_idx]
        t_list = train_by_cls[c_idx]
        if not v_list or not t_list:
            continue
        all_c = v_list + t_list
        lo, hi = min(all_c), max(all_c)
        if hi - lo <= 1000:
            slab = h5_feats[lo:hi + 1, :, :253]
            V = np.stack([slab[i - lo].reshape(-1) for i in v_list], axis=0)
            T = np.stack([slab[i - lo].reshape(-1) for i in t_list], axis=0)
        else:
            V = np.stack([h5_feats[i, :, :253].reshape(-1) for i in v_list], axis=0)
            T = np.stack([h5_feats[i, :, :253].reshape(-1) for i in t_list], axis=0)
        v_norm = np.linalg.norm(V, axis=1, keepdims=True) + 1e-8
        t_norm = np.linalg.norm(T, axis=1, keepdims=True).T + 1e-8
        max_c = np.max((V @ T.T) / (v_norm * t_norm), axis=1)
        for vi, mc in zip(v_list, max_c):
            max_cos_per_val[val_pos_map[vi]] = float(mc)

    v_rej = val_by_cls[reject_idx]
    t_rej = train_by_cls[reject_idx]
    if v_rej and t_rej:
        V_r = np.stack([np.load(ds.samples[i][0]).astype(np.float32)[:, :253].reshape(-1) for i in v_rej], axis=0)
        T_r = np.stack([np.load(ds.samples[i][0]).astype(np.float32)[:, :253].reshape(-1) for i in t_rej], axis=0)
        v_norm = np.linalg.norm(V_r, axis=1, keepdims=True) + 1e-8
        t_norm = np.linalg.norm(T_r, axis=1, keepdims=True).T + 1e-8
        max_c = np.max((V_r @ T_r.T) / (v_norm * t_norm), axis=1)
        for vi, mc in zip(v_rej, max_c):
            max_cos_per_val[val_pos_map[vi]] = float(mc)
    print(f"Cosine similarity done in {time.time() - t_cos:.2f}s.", flush=True)

    # 2. Exact stem-disjoint mapping from task_a_leakage_controlled.py:219-316
    print("Mapping HDF5 samples to disk .npy filenames via SHA256 (for subset b: stem-disjoint)...", flush=True)
    t_map = time.time()
    sample_filenames = [None] * n_total
    for idx in range(n_h5, n_total):
        sample_filenames[idx] = os.path.basename(ds.samples[idx][0])

    proc_dir = cfg.paths.processed_dir
    proc_del_dir = os.path.join(os.path.dirname(proc_dir), "processed_del")
    matched_h5 = 0
    for c_idx in range(300):
        cls_name = ds.classes[c_idx]
        c_indices = sorted(train_by_cls[c_idx] + val_by_cls[c_idx])
        if not c_indices:
            continue
        hash_to_names = defaultdict(list)
        for root_cand in (proc_dir, proc_del_dir):
            c_dir = os.path.join(root_cand, cls_name)
            if not os.path.isdir(c_dir):
                continue
            for fn in sorted(os.listdir(c_dir)):
                if not fn.endswith(".npy"):
                    continue
                fp = os.path.join(c_dir, fn)
                try:
                    arr = np.load(fp).astype(np.float32)
                    if arr.shape[1] > 506:
                        arr = arr[:, :506]
                    elif arr.shape[1] < 506:
                        arr = np.concatenate([arr, np.zeros((arr.shape[0], 506 - arr.shape[1]), dtype=np.float32)], axis=1)
                    h = hashlib.sha256(arr.tobytes()).hexdigest()
                    hash_to_names[h].append(fn)
                except Exception:
                    pass

        lo, hi = min(c_indices), max(c_indices)
        slab = h5_feats[lo:hi + 1]
        used_ptr = defaultdict(int)
        for idx in c_indices:
            arr_h5 = slab[idx - lo].astype(np.float32)
            h = hashlib.sha256(arr_h5.tobytes()).hexdigest()
            cands = hash_to_names.get(h, [])
            if cands:
                ptr = used_ptr[h]
                chosen = cands[ptr] if ptr < len(cands) else cands[0]
                used_ptr[h] += 1
                sample_filenames[idx] = chosen
                matched_h5 += 1

    print(f"SHA256 filename mapping done in {time.time() - t_map:.1f}s (matched {matched_h5}/{n_h5}).", flush=True)

    train_cls_stems_root = set()
    train_cls_stems_literal = set()
    for ti in train_idx:
        ti = int(ti)
        fn = sample_filenames[ti]
        if fn is None:
            continue
        c_i = int(labels[ti])
        train_cls_stems_root.add((c_i, strip_to_root_clip_id(fn)))
        train_cls_stems_literal.add((c_i, strip_aug_merge_tags(fn)))

    mask_b_root = np.zeros(len(val_idx), dtype=bool)
    mask_b_literal = np.zeros(len(val_idx), dtype=bool)
    for pos, vi in enumerate(val_idx):
        vi = int(vi)
        fn = sample_filenames[vi]
        if fn is None:
            continue
        c_i = int(labels[vi])
        if (c_i, strip_to_root_clip_id(fn)) not in train_cls_stems_root:
            mask_b_root[pos] = True
        if (c_i, strip_aug_merge_tags(fn)) not in train_cls_stems_literal:
            mask_b_literal[pos] = True

    mask_a = np.ones(len(val_idx), dtype=bool)
    mask_c = (max_cos_per_val < 0.90)

    print(
        f"Subset sizes: (a) all={int(mask_a.sum())} | "
        f"(b) stem-disjoint root={int(mask_b_root.sum())} (signs={int((mask_b_root & (y_val != reject_idx)).sum())}, rej={int((mask_b_root & (y_val == reject_idx)).sum())}) | "
        f"(b_lit) strip_aug_merge_mrg={int(mask_b_literal.sum())} | "
        f"(c) sim<0.90={int(mask_c.sum())} (signs={int((mask_c & (y_val != reject_idx)).sum())}, rej={int((mask_c & (y_val == reject_idx)).sum())})",
        flush=True,
    )

    # 3. Preload prepared 28,139 val tensors once for fast batched scoring
    print("Preloading prepared 28,139 held-out tensors...", flush=True)
    t_load = time.time()
    val_x = np.empty((len(val_idx), 20, 506), dtype=np.float32)
    val_prox = np.empty((len(val_idx), 20), dtype=np.float32)
    for pos, vi in enumerate(val_idx):
        vi = int(vi)
        if vi < n_h5:
            raw_s = h5_feats[vi].copy()
        else:
            raw_s = np.load(ds.samples[vi][0]).astype(np.float32)
        s_p, p_p = ISLDataset._prepare_sequence(raw_s, augment=False)
        val_x[pos] = s_p
        val_prox[pos] = p_p
    h5_f.close()
    print(f"Preloaded 28,139 val tensors in {time.time() - t_load:.2f}s.", flush=True)

    # 4. Score all 3 models on the 28,139 held-out samples
    models_spec = [
        ("baseline_model_pth", "models/model.pth", 0),
        ("nodann_best", "audit_icmai/dann_finetune/nodann_best.pth", 0),
        ("dann_best", "audit_icmai/dann_finetune/dann_best.pth", 4),
    ]
    model_probs = {}
    model_preds = {}
    for name, path, n_dom in models_spec:
        t_m = time.time()
        logits = score_model_on_val(path, n_dom, val_x, val_prox, device, batch_size=512)
        probs = torch.softmax(torch.from_numpy(logits), dim=1).numpy()
        model_probs[name] = probs
        model_preds[name] = np.argmax(probs, axis=1)
        print(f"Scored {name} ({path}) in {time.time() - t_m:.2f}s | all-28139 acc={100.0*np.mean(model_preds[name]==y_val):.2f}%", flush=True)

    # Verify baseline matches cached val_pt_logits.npy
    cached_base = np.load("audit_icmai/val_pt_logits.npy")
    base_match = bool(np.array_equal(model_preds["baseline_model_pth"], np.argmax(cached_base, axis=1)))
    print(f"Baseline top-1 match vs cached val_pt_logits.npy: {base_match}", flush=True)

    # 5. Compute (a), (b), (b_literal supplementary), and (c) metrics + threshold sweeps (t=0.5, 0.7)
    per_model_results = {}
    for name, path, n_dom in models_spec:
        yp = model_preds[name]
        pr = model_probs[name]
        per_model_results[name] = {
            "checkpoint": path,
            "num_domains": n_dom,
            "subset_a_all_28139": compute_subset_metrics(y_val[mask_a], yp[mask_a], reject_idx),
            "subset_b_stem_disjoint_root": compute_subset_metrics(y_val[mask_b_root], yp[mask_b_root], reject_idx),
            "subset_b_supplementary_literal_aug_merge_mrg": compute_subset_metrics(y_val[mask_b_literal], yp[mask_b_literal], reject_idx),
            "subset_c_sim_lt_0_90": compute_subset_metrics(y_val[mask_c], yp[mask_c], reject_idx),
            "confidence_threshold_sweep_on_a_all_28139": compute_threshold_sweep(y_val[mask_a], pr[mask_a], reject_idx, (0.5, 0.7)),
            "confidence_threshold_sweep_on_b_stem_disjoint_root": compute_threshold_sweep(y_val[mask_b_root], pr[mask_b_root], reject_idx, (0.5, 0.7)),
            "confidence_threshold_sweep_on_c_sim_lt_0_90": compute_threshold_sweep(y_val[mask_c], pr[mask_c], reject_idx, (0.5, 0.7)),
        }

    # 6. Per-category reject recall for all 23 reject categories on (b) stem-disjoint root
    all_23_dirs = sorted([
        d for d in os.listdir(neg_root)
        if os.path.isdir(os.path.join(neg_root, d))
    ])
    val_cat_all = defaultdict(list)
    val_cat_b_root = defaultdict(list)
    for pos, vi in enumerate(val_idx):
        vi = int(vi)
        if y_val[pos] == reject_idx:
            cat = os.path.basename(os.path.dirname(ds.samples[vi][0]))
            val_cat_all[cat].append(pos)
            if mask_b_root[pos]:
                val_cat_b_root[cat].append(pos)

    per_cat_b = {}
    for cat in all_23_dirs:
        b_positions = val_cat_b_root.get(cat, [])
        all_positions = val_cat_all.get(cat, [])
        if not b_positions:
            per_cat_b[cat] = {
                "heldout_all_count": len(all_positions),
                "subset_b_stem_disjoint_count": 0,
                "status_in_subset_b": "NOT FOUND",
                "baseline_model_pth_recall_pct": "NOT FOUND",
                "nodann_best_recall_pct": "NOT FOUND",
                "dann_best_recall_pct": "NOT FOUND",
                "tag": "MEASURED",
            }
            continue
        row = {
            "heldout_all_count": len(all_positions),
            "subset_b_stem_disjoint_count": len(b_positions),
            "tag": "MEASURED",
        }
        for name, _, _ in models_spec:
            n_c = len(b_positions)
            corr = int(np.sum(model_preds[name][b_positions] == reject_idx))
            row[f"{name}_recall_count"] = corr
            row[f"{name}_recall_pct"] = round(100.0 * corr / n_c, 2)
        per_cat_b[cat] = row

    output = {
        "experiment": "reject_finetune_leakage_and_threshold_check",
        "citations": {
            "heldout_split": "src/training/train.py:183-218; src/core/config.py:290-293 (val_split=0.30, random_seed=42)",
            "stem_disjoint_subset_b": "audit_icmai/task_a_leakage_controlled.py:38-66, 219-316 (strip_to_root_clip_id stripping _aug/_merge/_mrg and splice/blend tags per (class, base_stem))",
            "sim_lt_0_90_subset_c": "audit_icmai/task_a_leakage_controlled.py:158-207 (5,060-D flattened 20x253 max same-class cosine similarity to train_idx < 0.90)",
            "reject_categories_23": "src/preprocessing/dataset.py:135-145 (assets/processed_negatives/<category>/*.npy)",
            "finetune_checkpoints": "audit_icmai/dann_finetune/dann_finetune_3ep.py (3-epoch fine-tune from models/model.pth)",
        },
        "subset_counts": {
            "a_all_28139": {"n_total": int(mask_a.sum()), "n_signs": int((y_val != reject_idx).sum()), "n_reject": int((y_val == reject_idx).sum()), "tag": "MEASURED"},
            "b_stem_disjoint_root": {
                "n_total": int(mask_b_root.sum()),
                "n_signs": int((mask_b_root & (y_val != reject_idx)).sum()),
                "n_reject": int((mask_b_root & (y_val == reject_idx)).sum()),
                "hdf5_sha256_matched": matched_h5,
                "tag": "MEASURED",
            },
            "b_supplementary_literal_aug_merge_mrg": {
                "n_total": int(mask_b_literal.sum()),
                "n_signs": int((mask_b_literal & (y_val != reject_idx)).sum()),
                "n_reject": int((mask_b_literal & (y_val == reject_idx)).sum()),
                "tag": "MEASURED",
            },
            "c_sim_lt_0_90": {
                "n_total": int(mask_c.sum()),
                "n_signs": int((mask_c & (y_val != reject_idx)).sum()),
                "n_reject": int((mask_c & (y_val == reject_idx)).sum()),
                "tag": "MEASURED",
            },
        },
        "models": per_model_results,
        "per_category_reject_recall_on_b_stem_disjoint_root": {
            "num_categories_on_disk": len(all_23_dirs),
            "num_categories_present_in_b": sum(1 for c in all_23_dirs if len(val_cat_b_root.get(c, [])) > 0),
            "total_rejects_in_b": int((mask_b_root & (y_val == reject_idx)).sum()),
            "categories_23": per_cat_b,
        },
        "wall_time_sec": {"value": round(time.time() - t0, 2), "tag": "MEASURED"},
    }

    out_path = "audit_icmai/reject_finetune_check.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)
    print(f"Saved {out_path} in {output['wall_time_sec']['value']}s", flush=True)


if __name__ == "__main__":
    main()
