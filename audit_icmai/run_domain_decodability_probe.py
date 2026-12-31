"""
Task D1 (No Training): Domain-decodability linear probe on models/model.pth (which has no DANN head).
- Extracts the 128-D pooled features (`outputs["features"]` before `self.fc`, src/training/model.py:830-845)
  for all 93,798 samples using the canonical split (65,659 train / 28,139 held-out, seed=42).
- Assigns canonical 4-domain labels (MVI, cvae, unknown, webcam) to the 3,915 NPY negatives via the exact
  filename-prefix rule of src/tools/compile_hdf5.py:72-85 (fixing src/preprocessing/dataset.py:120-134's
  second-token underscore bug), AND also runs an HDF5-only sensitivity probe (excluding the 3,915 NPY negatives).
- Fits LogisticRegression(class_weight='balanced') on train features and evaluates balanced accuracy and
  per-domain recall (with counts) on held-out features.
- Writes audit_icmai/domain_decodability_probe.json (no edits outside audit_icmai/).
"""
import os
import sys
import json
import time
from collections import Counter

import h5py
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score, accuracy_score, confusion_matrix, precision_recall_fscore_support

sys.path.insert(0, os.getcwd())
from src.core.config import get_config
from src.preprocessing.dataset import ISLDataset
from src.training.train import _disjoint_stratified_split, _sample_label
from src.training.model import SignLanguageGRU


def canonical_domain_from_filename_strict(fname: str) -> str:
    """Exact rule from src/tools/compile_hdf5.py:72-85."""
    if fname.startswith("webcam_"):
        return "webcam"
    elif fname.startswith("MVI_"):
        return "MVI"
    elif fname.startswith("cvae_"):
        return "cvae"
    else:
        return "unknown"


def canonical_domain_from_filename_prefix(fname: str) -> str:
    """Prefix rule matching audit_icmai/task1_eval_audit.py:206-213 (handles optional missing underscore)."""
    if fname.startswith("webcam"):
        return "webcam"
    elif fname.startswith("MVI"):
        return "MVI"
    elif fname.startswith("cvae"):
        return "cvae"
    else:
        return "unknown"


def fit_and_eval_probe(
    X_train: np.ndarray,
    d_train: np.ndarray,
    X_val: np.ndarray,
    d_val: np.ndarray,
    domain_names: list,
    standardize: bool = False,
) -> dict:
    t0 = time.time()
    if standardize:
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_train)
        X_va = scaler.transform(X_val)
    else:
        X_tr = X_train
        X_va = X_val

    clf = LogisticRegression(
        class_weight="balanced",
        max_iter=2000,
        random_state=42,
        solver="lbfgs",
    )
    clf.fit(X_tr, d_train)
    fit_sec = time.time() - t0

    pred_va = clf.predict(X_va)
    pred_tr = clf.predict(X_tr)

    bal_acc_va = float(balanced_accuracy_score(d_val, pred_va))
    bal_acc_tr = float(balanced_accuracy_score(d_train, pred_tr))
    acc_va = float(accuracy_score(d_val, pred_va))
    acc_tr = float(accuracy_score(d_train, pred_tr))

    prec, rec, f1, sup = precision_recall_fscore_support(
        d_val, pred_va, labels=np.arange(len(domain_names)), zero_division=0
    )
    cm = confusion_matrix(d_val, pred_va, labels=np.arange(len(domain_names)))
    tr_counts = Counter(int(x) for x in d_train)

    per_domain = {}
    for idx_d, d_name in enumerate(domain_names):
        n_va = int(sup[idx_d])
        corr_va = int(cm[idx_d, idx_d])
        per_domain[d_name] = {
            "domain_idx": idx_d,
            "train_count": int(tr_counts[idx_d]),
            "heldout_count": n_va,
            "heldout_correct": corr_va,
            "heldout_recall_pct": round(float(rec[idx_d]) * 100.0, 2),
            "heldout_precision_pct": round(float(prec[idx_d]) * 100.0, 2),
            "heldout_f1_pct": round(float(f1[idx_d]) * 100.0, 2),
            "tag": "MEASURED",
        }

    return {
        "standardized_features": standardize,
        "solver": "lbfgs",
        "max_iter": 2000,
        "converged_n_iter": [int(x) for x in np.atleast_1d(clf.n_iter_)],
        "fit_wall_time_sec": {"value": round(fit_sec, 2), "tag": "MEASURED"},
        "train_total": {"value": int(len(d_train)), "tag": "MEASURED"},
        "heldout_total": {"value": int(len(d_val)), "tag": "MEASURED"},
        "heldout_balanced_acc_pct": {"value": round(bal_acc_va * 100.0, 2), "exact": round(bal_acc_va * 100.0, 4), "tag": "MEASURED"},
        "heldout_overall_acc_pct": {"value": round(acc_va * 100.0, 2), "exact": round(acc_va * 100.0, 4), "tag": "MEASURED"},
        "train_balanced_acc_pct": {"value": round(bal_acc_tr * 100.0, 2), "tag": "MEASURED"},
        "train_overall_acc_pct": {"value": round(acc_tr * 100.0, 2), "tag": "MEASURED"},
        "chance_balanced_acc_4domains_pct": {"value": 25.0, "tag": "STATED"},
        "per_domain_heldout": per_domain,
        "confusion_matrix_heldout_rows_true_cols_pred": {
            "domain_order": domain_names,
            "matrix": cm.tolist(),
            "tag": "MEASURED",
        },
    }


def main():
    t0 = time.time()
    cfg = get_config()
    device = torch.device("cpu")
    torch.set_num_threads(cfg.hardware.num_threads)

    # 1. Load dataset & canonical split (65,659 train / 28,139 held-out, seed=42)
    neg_root = os.path.join(os.path.dirname(cfg.paths.processed_dir), "processed_negatives")
    ds = ISLDataset(augment=False, oversample=False, neg_root=neg_root)
    n_total = len(ds)
    n_h5 = ds.num_hdf5_samples
    n_npy = n_total - n_h5
    reject_idx = ds.class_to_idx.get("__reject__", 300)

    labels = np.array([_sample_label(s) for s in ds.samples], dtype=np.int64)
    train_idx, val_idx = _disjoint_stratified_split(
        ds.samples, labels, cfg.training.val_split, cfg.training.random_seed
    )

    # Inspect canonical 4 HDF5 domains vs buggy hybrid ds.domains
    with h5py.File(ds.h5_path, "r") as f:
        h5_domain_map = json.loads(f["domain_names"][()])  # e.g. {'MVI': 0, 'cvae': 1, 'unknown': 2, 'webcam': 3}
        h5_domains_arr = f["domains"][:].astype(np.int64)

    canonical_domains = [None] * len(h5_domain_map)
    for name, idx_d in h5_domain_map.items():
        canonical_domains[idx_d] = name
    print(f"Canonical 4 HDF5 domains: {h5_domain_map} (buggy hybrid len(ds.domains)={len(ds.domains)})", flush=True)

    # Assign canonical 4-domain labels to all 93,798 samples
    domains_all = np.empty(n_total, dtype=np.int64)
    domains_all[:n_h5] = h5_domains_arr

    strict_vs_prefix_diffs = 0
    neg_domain_counts_all = Counter()
    for idx in range(n_h5, n_total):
        fpath = ds.samples[idx][0]
        fname = os.path.basename(fpath)
        d_strict = canonical_domain_from_filename_strict(fname)
        d_pref = canonical_domain_from_filename_prefix(fname)
        if d_strict != d_pref:
            strict_vs_prefix_diffs += 1
        d_idx = h5_domain_map[d_strict]
        domains_all[idx] = d_idx
        neg_domain_counts_all[d_strict] += 1

    print(
        f"Assigned canonical 4-domain labels to {n_npy} NPY negatives: {dict(neg_domain_counts_all)} "
        f"(strict compile_hdf5 vs relaxed prefix diffs = {strict_vs_prefix_diffs})",
        flush=True,
    )

    # 2. Load models/model.pth and verify it has NO DANN head
    ckpt_path = "models/model.pth"
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    sd = ckpt.get("model_state_dict", ckpt)
    domain_keys_in_ckpt = [k for k in sd.keys() if k.startswith("domain_classifier")]
    assert len(domain_keys_in_ckpt) == 0, f"Unexpected domain keys: {domain_keys_in_ckpt}"

    model = SignLanguageGRU(num_classes=ckpt.get("num_classes", 301), num_domains=0).to(device)
    model.load_state_dict(sd, strict=True)
    model.eval()
    print(
        f"Loaded {ckpt_path}: domain_classifier={model.domain_classifier}, "
        f"hidden_dim={model.hidden_dim}, fc[0]={model.fc[0]}",
        flush=True,
    )

    # 3. Extract 128-D pooled features (`outputs['features']`, model.py:830-845) for all 93,798 samples
    feats_cache_path = "audit_icmai/pooled_128d_features_all93798.npy"
    t_ext = time.time()
    if os.path.exists(feats_cache_path):
        all_feats = np.load(feats_cache_path)
        assert all_feats.shape == (int(n_total), int(model.hidden_dim)), f"Unexpected cache shape {all_feats.shape}"
        ext_sec = 0.0
        print(f"Loaded cached 128-D features {all_feats.shape} from {feats_cache_path}", flush=True)
    else:
        all_feats = np.empty((int(n_total), int(model.hidden_dim)), dtype=np.float32)

        batch_size = 512
        h5_f = h5py.File(ds.h5_path, "r")
        h5_feats_ds = h5_f["features"]

        print(f"Extracting 128-D pooled features for {n_h5} HDF5 samples...", flush=True)
        with torch.inference_mode():
            for start in range(0, int(n_h5), batch_size):
                end = min(start + batch_size, int(n_h5))
                raw_slab = h5_feats_ds[start:end]  # (B, 20, 506)
                prep_batch = np.empty_like(raw_slab, dtype=np.float32)
                prox_batch = np.empty((end - start, 20), dtype=np.float32)
                for k in range(end - start):
                    s_p, p_p = ISLDataset._prepare_sequence(raw_slab[k].copy(), augment=False)
                    prep_batch[k] = s_p
                    prox_batch[k] = p_p
                bx = torch.from_numpy(prep_batch)
                bp = torch.from_numpy(prox_batch)
                out = model(bx, proximity=bp)
                all_feats[start:end] = out["features"].numpy()
                if (start // batch_size) % 40 == 0:
                    print(f"  HDF5 extracted {end}/{n_h5} ({time.time() - t_ext:.1f}s)", flush=True)
        h5_f.close()

        print(f"Extracting 128-D pooled features for {n_npy} NPY negative samples...", flush=True)
        with torch.inference_mode():
            for start in range(int(n_h5), int(n_total), batch_size):
                end = min(start + batch_size, int(n_total))
                prep_batch = np.empty((end - start, 20, 506), dtype=np.float32)
                prox_batch = np.empty((end - start, 20), dtype=np.float32)
                for k, idx_s in enumerate(range(start, end)):
                    raw_s = np.load(ds.samples[idx_s][0]).astype(np.float32)
                    s_p, p_p = ISLDataset._prepare_sequence(raw_s, augment=False)
                    prep_batch[k] = s_p
                    prox_batch[k] = p_p
                bx = torch.from_numpy(prep_batch)
                bp = torch.from_numpy(prox_batch)
                out = model(bx, proximity=bp)
                all_feats[start:end] = out["features"].numpy()

        ext_sec = time.time() - t_ext
        np.save(feats_cache_path, all_feats)
        print(f"Extracted all {all_feats.shape} features in {ext_sec:.2f}s -> saved {feats_cache_path}", flush=True)

    # Sanity check: pass held-out features through model.fc in eval mode and verify exact logit match with val_pt_logits.npy!
    with torch.inference_mode():
        fc_check_logits = model.fc(torch.from_numpy(all_feats[val_idx])).numpy()
    val_cached_logits = np.load("audit_icmai/val_pt_logits.npy")
    max_fc_diff = float(np.max(np.abs(fc_check_logits - val_cached_logits)))
    print(f"Verification: max |model.fc(extracted_128d_val) - val_pt_logits.npy| = {max_fc_diff:.3e}", flush=True)
    assert max_fc_diff < 1e-4, f"Feature extraction mismatch vs val_pt_logits: {max_fc_diff}"

    # 4. Fit logistic regression probes on train features, evaluate on held-out features
    X_train_all = all_feats[train_idx]
    d_train_all = domains_all[train_idx]
    X_val_all = all_feats[val_idx]
    d_val_all = domains_all[val_idx]

    print("Fitting LogisticRegression(class_weight='balanced') on all 93,798 split (65,659 train -> 28,139 held-out)...", flush=True)
    probe_all_raw = fit_and_eval_probe(X_train_all, d_train_all, X_val_all, d_val_all, canonical_domains, standardize=False)
    probe_all_std = fit_and_eval_probe(X_train_all, d_train_all, X_val_all, d_val_all, canonical_domains, standardize=True)

    # Also fit HDF5-only probe (excluding the 3,915 NPY negatives: 62,918 train -> 26,965 held-out)
    train_h5_mask = (train_idx < n_h5)
    val_h5_mask = (val_idx < n_h5)
    print("Fitting sensitivity probe excluding 3,915 NPY negatives (62,918 train -> 26,965 held-out)...", flush=True)
    probe_h5_only_raw = fit_and_eval_probe(
        X_train_all[train_h5_mask], d_train_all[train_h5_mask],
        X_val_all[val_h5_mask], d_val_all[val_h5_mask],
        canonical_domains, standardize=False,
    )

    # Breakdown of NPY negatives across train vs held-out by domain
    neg_train_idx = train_idx[train_idx >= n_h5]
    neg_val_idx = val_idx[val_idx >= n_h5]
    neg_train_by_dom = Counter(canonical_domains[int(d)] for d in domains_all[neg_train_idx])
    neg_val_by_dom = Counter(canonical_domains[int(d)] for d in domains_all[neg_val_idx])

    results = {
        "experiment": "task_d1_domain_decodability_probe",
        "mandatory_interpretation_statement": (
            "High decodability means the features carry source information, which DANN is meant to remove. "
            "It does NOT show that DANN would improve accuracy."
        ),
        "checkpoint_inspected": {
            "path": ckpt_path,
            "has_dann_domain_classifier_head": False,
            "domain_classifier_keys_in_state_dict": domain_keys_in_ckpt,
            "pooled_feature_tensor": "outputs['features'] (128-D context vector right before self.fc)",
            "feature_dim": {"value": int(model.hidden_dim), "tag": "MEASURED", "citation": "src/training/model.py:475, 830-845"},
            "verification_max_diff_fc_logits_vs_cached_val": {"value": max_fc_diff, "tag": "MEASURED"},
        },
        "split_and_domain_assignment": {
            "total_samples": {"value": n_total, "hdf5_signs": n_h5, "npy_negatives": n_npy, "tag": "MEASURED"},
            "train_samples": {"value": int(len(train_idx)), "hdf5_signs": int(train_h5_mask.sum()), "npy_negatives": int(len(neg_train_idx)), "tag": "MEASURED"},
            "heldout_samples": {"value": int(len(val_idx)), "hdf5_signs": int(val_h5_mask.sum()), "npy_negatives": int(len(neg_val_idx)), "tag": "MEASURED"},
            "split_citation": "src/training/train.py:183-218 (_disjoint_stratified_split); src/core/config.py:290-293 (val_split=0.30, random_seed=42)",
            "canonical_4_domains": {"mapping": h5_domain_map, "tag": "MEASURED", "citation": "src/tools/compile_hdf5.py:72-85"},
            "npy_negatives_domain_rule": {
                "explanation": (
                    "The 89,883 HDF5 sign samples store canonical 4-domain IDs from src/tools/compile_hdf5.py:72-85 "
                    "(webcam_* -> webcam, MVI_* -> MVI, cvae_* -> cvae, else unknown). On the 3,915 NPY negatives, "
                    "src/preprocessing/dataset.py:120-134 has a bug (`f\"{parts[0]}_{parts[1]}\"`) that appends the "
                    "second filename token (timestamp/clip ID), inflating len(ds.domains) from 4 to 2,299+. "
                    "We assign the 3,915 NPY negatives using the exact canonical prefix rule of compile_hdf5.py:72-85."
                ),
                "buggy_isl_dataset_domains_count": {"value": int(len(ds.domains)), "tag": "MEASURED", "citation": "src/preprocessing/dataset.py:120-134"},
                "strict_vs_relaxed_prefix_differences_on_3915_negatives": {"value": strict_vs_prefix_diffs, "tag": "MEASURED"},
                "npy_negatives_total_by_domain": {k: int(neg_domain_counts_all.get(k, 0)) for k in canonical_domains},
                "npy_negatives_train_by_domain": {k: int(neg_train_by_dom.get(k, 0)) for k in canonical_domains},
                "npy_negatives_heldout_by_domain": {k: int(neg_val_by_dom.get(k, 0)) for k in canonical_domains},
                "tag": "MEASURED",
            },
        },
        "feature_extraction_wall_time_sec": {"value": round(ext_sec, 2), "tag": "MEASURED"},
        "primary_probe_all_93798_raw_128d": probe_all_raw,
        "supplementary_probe_all_93798_standardized_128d": probe_all_std,
        "supplementary_probe_hdf5_signs_only_89883_excluding_negatives": probe_h5_only_raw,
        "total_wall_time_sec": {"value": round(time.time() - t0, 2), "tag": "MEASURED"},
    }

    def _np_default(o):
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        raise TypeError(f"Object of type {type(o).__name__} is not JSON serializable")

    out_json = "audit_icmai/domain_decodability_probe.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=_np_default)

    print("\n=== TASK D1 SUMMARY ===")
    print(json.dumps({
        "primary_probe_all_93798": {
            "heldout_balanced_acc_pct": probe_all_raw["heldout_balanced_acc_pct"],
            "heldout_overall_acc_pct": probe_all_raw["heldout_overall_acc_pct"],
            "per_domain_heldout": probe_all_raw["per_domain_heldout"],
        },
        "standardized_check_balanced_acc_pct": probe_all_std["heldout_balanced_acc_pct"],
        "hdf5_only_89883_balanced_acc_pct": probe_h5_only_raw["heldout_balanced_acc_pct"],
    }, indent=2))
    print(f"Saved {out_json}", flush=True)


if __name__ == "__main__":
    main()
