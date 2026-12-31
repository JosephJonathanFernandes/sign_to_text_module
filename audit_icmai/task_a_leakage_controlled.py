"""
Task A: Leakage-controlled held-out validation accuracy & Macro F1.
Read-only audit (no repo files modified).
Computes on the 28,139 held-out val samples (models/model.pth):
  1. Max same-class cosine similarity to any train_idx sample in 5,060-D flattened space (20x253).
     Reports n, accuracy, and macro F1 (301 classes & 300 signs) for:
       - Full val set (all 28,139)
       - max_sim < 0.99
       - max_sim < 0.95
       - max_sim < 0.90
  2. Base recording stem disjointness: maps HDF5 & NPY samples to their .npy filenames in
     assets/processed/ (via SHA256 array matching per class) and assets/processed_negatives/,
     strips _aug/_merge/_mrg tags (and also tests full root-clip stem stripping), and reports
     n, accuracy, and macro F1 on val samples whose base stem does NOT appear in train_idx.
Also saves audit_icmai/val_pt_logits.npy for Task B exact ONNX parity verification.
"""
import os
import re
import sys
import json
import time
import hashlib
from collections import defaultdict

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

sys.path.insert(0, os.getcwd())
from src.core.config import get_config
from src.preprocessing.dataset import ISLDataset
from src.training.train import _disjoint_stratified_split, _sample_label
from src.training.model import SignLanguageGRU


def strip_aug_merge_tags(filename: str) -> str:
    """Strip .npy and _aug / _merge / _mrg suffixes as specified."""
    stem = os.path.basename(filename)
    if stem.lower().endswith(".npy"):
        stem = stem[:-4]
    # Strip from first occurrence of _aug, _merge, or _mrg
    m = re.search(r"(_aug|_merge|_mrg)", stem, flags=re.IGNORECASE)
    if m:
        stem = stem[:m.start()]
    return stem


def strip_to_root_clip_id(filename: str) -> str:
    """Also strip intermediate splice/blend operation names before _merge (e.g. webcam_123_crossfade_splice_merge_0 -> webcam_123)."""
    stem = strip_aug_merge_tags(filename)
    m_web = re.match(r"^(webcam_\d+)", stem)
    if m_web:
        return m_web.group(1)
    m_mvi = re.match(r"^(MVI_\d+)", stem, flags=re.IGNORECASE)
    if m_mvi:
        return m_mvi.group(1)
    # Strip known merge_augmentations operation tags
    stem = re.sub(
        r"_(crossfade_splice|tempo_aligned_splice|multi_splice|splice|hybrid|blend_then_noise|blend|proximity_only_swap|hand_swap).*$",
        "",
        stem,
        flags=re.IGNORECASE,
    )
    return stem


def compute_subset_metrics(y_true_sub: np.ndarray, y_pred_sub: np.ndarray, reject_idx: int, total_classes: int = 301) -> dict:
    n = int(len(y_true_sub))
    if n == 0:
        return {"n": 0}
    acc_301 = float(accuracy_score(y_true_sub, y_pred_sub))
    # Macro F1 across all 301 classes (zero_division=0) AND across classes actually present in subset
    _, _, mf1_301_all, _ = precision_recall_fscore_support(
        y_true_sub, y_pred_sub, labels=np.arange(total_classes), average="macro", zero_division=0
    )
    present_301 = np.unique(y_true_sub)
    _, _, mf1_301_present, _ = precision_recall_fscore_support(
        y_true_sub, y_pred_sub, labels=present_301, average="macro", zero_division=0
    )

    sign_mask = (y_true_sub != reject_idx)
    n_signs = int(sign_mask.sum())
    n_reject = int((~sign_mask).sum())
    if n_signs > 0:
        yt_s = y_true_sub[sign_mask]
        yp_s = y_pred_sub[sign_mask]
        acc_300 = float(accuracy_score(yt_s, yp_s))
        _, _, mf1_300_all, _ = precision_recall_fscore_support(
            yt_s, yp_s, labels=np.arange(300), average="macro", zero_division=0
        )
        present_300 = np.unique(yt_s)
        _, _, mf1_300_present, _ = precision_recall_fscore_support(
            yt_s, yp_s, labels=present_300, average="macro", zero_division=0
        )
    else:
        acc_300 = mf1_300_all = mf1_300_present = 0.0
        present_300 = np.array([])

    return {
        "n": n,
        "n_signs": n_signs,
        "n_reject": n_reject,
        "classes_with_support_301": int(len(present_301)),
        "classes_with_support_300": int(len(present_300)),
        "acc_301_pct": round(acc_301 * 100.0, 2),
        "macro_f1_301_all_labels_pct": round(float(mf1_301_all) * 100.0, 2),
        "macro_f1_301_present_labels_pct": round(float(mf1_301_present) * 100.0, 2),
        "acc_300_signs_pct": round(acc_300 * 100.0, 2),
        "macro_f1_300_all_labels_pct": round(float(mf1_300_all) * 100.0, 2),
        "macro_f1_300_present_labels_pct": round(float(mf1_300_present) * 100.0, 2),
    }


def main():
    t0 = time.time()
    cfg = get_config()
    torch.set_num_threads(cfg.hardware.num_threads)

    neg_root = os.path.join(os.path.dirname(cfg.paths.processed_dir), "processed_negatives")
    ds = ISLDataset(augment=False, oversample=False, neg_root=neg_root)
    n_total = len(ds)
    reject_idx = ds.class_to_idx.get("__reject__", 300)
    labels = np.array([_sample_label(s) for s in ds.samples], dtype=np.int64)
    train_idx, val_idx = _disjoint_stratified_split(
        ds.samples, labels, cfg.training.val_split, cfg.training.random_seed
    )

    # 1. Run PyTorch models/model.pth on all 28,139 val samples & cache logits (or reuse cached logits)
    t_ev = time.time()
    if os.path.exists("audit_icmai/val_pt_logits.npy"):
        val_logits = np.load("audit_icmai/val_pt_logits.npy")
        y_true_val = labels[val_idx].astype(np.int64)
        y_pred_val = np.argmax(val_logits, axis=1)
        print(f"Loaded cached audit_icmai/val_pt_logits.npy ({val_logits.shape}) in {time.time() - t_ev:.2f}s. Overall acc = {100*np.mean(y_true_val == y_pred_val):.2f}%", flush=True)
    else:
        ckpt = torch.load("models/model.pth", map_location="cpu", weights_only=False)
        model = SignLanguageGRU(num_classes=ckpt["num_classes"]).eval()
        model.load_state_dict(ckpt["model_state_dict"], strict=True)

        print(f"Evaluating models/model.pth on {len(val_idx)} val samples (batch=128)...", flush=True)
        val_loader = DataLoader(Subset(ds, val_idx.tolist()), batch_size=128, shuffle=False, num_workers=0)
        logits_list = []
        y_true_val = []
        with torch.no_grad():
            for seqs, prox, lbls, _, _ in val_loader:
                out = model(seqs, proximity=prox)["sign_logits"].numpy()
                logits_list.append(out)
                y_true_val.append(lbls.numpy())
        val_logits = np.concatenate(logits_list, axis=0)
        y_true_val = np.concatenate(y_true_val, axis=0)
        y_pred_val = np.argmax(val_logits, axis=1)
        np.save("audit_icmai/val_pt_logits.npy", val_logits)
        print(f"PyTorch val pass done in {time.time() - t_ev:.1f}s. Overall acc = {100*np.mean(y_true_val == y_pred_val):.2f}%", flush=True)

    # 2. Compute exact max same-class cosine similarity in 5,060-D flattened space (20x253) aligned to val_idx order!
    print("Computing exact 5,060-D max same-class cosine similarity per val sample...", flush=True)
    t_cs = time.time()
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
        cos_mat = (V @ T.T) / (v_norm * t_norm)
        max_c = np.max(cos_mat, axis=1)
        for vi, mc in zip(v_list, max_c):
            max_cos_per_val[val_pos_map[vi]] = float(mc)

    # Reject class (NPY files)
    v_rej = val_by_cls[reject_idx]
    t_rej = train_by_cls[reject_idx]
    if v_rej and t_rej:
        V_r = np.stack([np.load(ds.samples[i][0]).astype(np.float32)[:, :253].reshape(-1) for i in v_rej], axis=0)
        T_r = np.stack([np.load(ds.samples[i][0]).astype(np.float32)[:, :253].reshape(-1) for i in t_rej], axis=0)
        v_norm = np.linalg.norm(V_r, axis=1, keepdims=True) + 1e-8
        t_norm = np.linalg.norm(T_r, axis=1, keepdims=True).T + 1e-8
        cos_mat = (V_r @ T_r.T) / (v_norm * t_norm)
        max_c = np.max(cos_mat, axis=1)
        for vi, mc in zip(v_rej, max_c):
            max_cos_per_val[val_pos_map[vi]] = float(mc)

    print(f"Cosine similarity done in {time.time() - t_cs:.2f}s.", flush=True)

    cos_subsets = {
        "all_val": compute_subset_metrics(y_true_val, y_pred_val, reject_idx),
        "cos_sim_ge_0.99": compute_subset_metrics(y_true_val[max_cos_per_val >= 0.99], y_pred_val[max_cos_per_val >= 0.99], reject_idx),
        "cos_sim_lt_0.99": compute_subset_metrics(y_true_val[max_cos_per_val < 0.99], y_pred_val[max_cos_per_val < 0.99], reject_idx),
        "cos_sim_lt_0.95": compute_subset_metrics(y_true_val[max_cos_per_val < 0.95], y_pred_val[max_cos_per_val < 0.95], reject_idx),
        "cos_sim_lt_0.90": compute_subset_metrics(y_true_val[max_cos_per_val < 0.90], y_pred_val[max_cos_per_val < 0.90], reject_idx),
    }
    print("Cosine-filtered subsets:", json.dumps(cos_subsets, indent=2), flush=True)

    # 3. Map HDF5 samples (0..89882) back to exact .npy filenames in assets/processed/ (and processed_del/ if needed)
    print("Mapping HDF5 samples to disk .npy filenames via SHA256...", flush=True)
    t_map = time.time()
    sample_filenames = [None] * n_total
    # NPY reject samples already store exact filepath
    for idx in range(ds.num_hdf5_samples, n_total):
        sample_filenames[idx] = os.path.basename(ds.samples[idx][0])

    proc_dir = cfg.paths.processed_dir
    proc_del_dir = os.path.join(os.path.dirname(proc_dir), "processed_del")
    matched_h5 = 0
    unmatched_h5 = 0

    for c_idx in range(300):
        cls_name = ds.classes[c_idx]
        c_indices = sorted(train_by_cls[c_idx] + val_by_cls[c_idx])
        if not c_indices:
            continue
        # Hash all candidate .npy files in processed/<cls_name> (and processed_del/<cls_name> as fallback)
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
            else:
                unmatched_h5 += 1

    h5_f.close()
    print(f"Filename SHA256 mapping done in {time.time() - t_map:.1f}s: matched={matched_h5}/{ds.num_hdf5_samples}, unmatched={unmatched_h5}", flush=True)

    # Compute stem-disjoint val accuracy (per-class stem disjointness AND global stem disjointness!)
    # Method 1: Strip _aug / _merge / _mrg tags (exact prompt specification)
    # Note: webcam_<ts> stems are unique per recording; cvae_0001 stems collide across classes if not scoped by (class, stem),
    # so let's check BOTH (class, stem) disjointness AND global stem disjointness!
    train_cls_stems_literal = set()
    train_global_stems_literal = set()
    train_cls_stems_root = set()

    for ti in train_idx:
        ti = int(ti)
        fn = sample_filenames[ti]
        if fn is None:
            continue
        st_lit = strip_aug_merge_tags(fn)
        st_root = strip_to_root_clip_id(fn)
        c_i = int(labels[ti])
        train_cls_stems_literal.add((c_i, st_lit))
        train_global_stems_literal.add(st_lit)
        train_cls_stems_root.add((c_i, st_root))

    mask_mapped = np.zeros(len(val_idx), dtype=bool)
    mask_disjoint_cls_literal = np.zeros(len(val_idx), dtype=bool)
    mask_disjoint_global_literal = np.zeros(len(val_idx), dtype=bool)
    mask_disjoint_cls_root = np.zeros(len(val_idx), dtype=bool)

    for pos, vi in enumerate(val_idx):
        vi = int(vi)
        fn = sample_filenames[vi]
        if fn is None:
            continue
        mask_mapped[pos] = True
        c_i = int(labels[vi])
        st_lit = strip_aug_merge_tags(fn)
        st_root = strip_to_root_clip_id(fn)
        if (c_i, st_lit) not in train_cls_stems_literal:
            mask_disjoint_cls_literal[pos] = True
        if st_lit not in train_global_stems_literal:
            mask_disjoint_global_literal[pos] = True
        if (c_i, st_root) not in train_cls_stems_root:
            mask_disjoint_cls_root[pos] = True

    def _np_default(o):
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        raise TypeError(f"Object of type {type(o).__name__} is not JSON serializable")

    stem_results = {
        "hdf5_matched_to_npy_count": int(matched_h5),
        "hdf5_total": int(ds.num_hdf5_samples),
        "hdf5_matched_pct": round(100.0 * float(matched_h5) / float(ds.num_hdf5_samples), 2),
        "val_mapped_count": int(mask_mapped.sum()),
        "val_total": int(len(val_idx)),
        "disjoint_stem_strip_aug_merge_mrg_same_class": compute_subset_metrics(
            y_true_val[mask_disjoint_cls_literal], y_pred_val[mask_disjoint_cls_literal], reject_idx
        ),
        "overlapping_stem_strip_aug_merge_mrg_same_class": compute_subset_metrics(
            y_true_val[mask_mapped & ~mask_disjoint_cls_literal], y_pred_val[mask_mapped & ~mask_disjoint_cls_literal], reject_idx
        ),
        "disjoint_stem_strip_aug_merge_mrg_global": compute_subset_metrics(
            y_true_val[mask_disjoint_global_literal], y_pred_val[mask_disjoint_global_literal], reject_idx
        ),
        "disjoint_root_clip_id_strip_all_splice_tags_same_class": compute_subset_metrics(
            y_true_val[mask_disjoint_cls_root], y_pred_val[mask_disjoint_cls_root], reject_idx
        ),
        "overlapping_root_clip_id_same_class": compute_subset_metrics(
            y_true_val[mask_mapped & ~mask_disjoint_cls_root], y_pred_val[mask_mapped & ~mask_disjoint_cls_root], reject_idx
        ),
    }
    print("Stem-disjoint results:", json.dumps(stem_results, indent=2, default=_np_default), flush=True)

    out = {
        "cosine_similarity_subsets_5060d": cos_subsets,
        "base_stem_disjoint_subsets": stem_results,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    with open("audit_icmai/task_a_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, default=_np_default)
    print(f"Saved audit_icmai/task_a_results.json in {out['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
