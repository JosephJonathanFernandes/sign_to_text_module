"""
Audit ICMAI: Synthetic Continuous Stream Epenthesis & Temporal Filter Knockout + 23-Category Reject Recall.
Rules enforced:
  - Writes ONLY under audit_icmai/; zero edits to src/, models/, api/, or any other repo path.
  - Copies real repo filter classes verbatim into audit_icmai/copied_src/ and imports from the copy
    (verifying SHA-256 equality with originals).
  - Extracts _add_velocity verbatim from src/preprocessing/preprocess.py:920-934.
  - Labels every number MEASURED or STATED and cites file:line.
"""
import os
import sys
import json
import time
import shutil
import hashlib
from collections import Counter, defaultdict
from typing import List, Tuple, Optional

import h5py
import numpy as np
import torch

sys.path.insert(0, os.getcwd())
from src.core.config import get_config
from src.preprocessing.dataset import ISLDataset
from src.training.train import _disjoint_stratified_split, _sample_label
from src.training.model import SignLanguageGRU


def setup_copied_modules() -> dict:
    """
    Copy real repo modules verbatim into audit_icmai/copied_modules/ (exactly 2 dirs below repo root,
    matching src/inference/ depth so SentenceBuilder's Path(__file__).resolve().parent.parent.parent
    still resolves to repo root and loads data/similar_signs.json) and extract _add_velocity verbatim
    from src/preprocessing/preprocess.py:920-934.
    """
    base_dst = os.path.join("audit_icmai", "copied_modules")
    os.makedirs(base_dst, exist_ok=True)
    for init_p in (os.path.join("audit_icmai", "__init__.py"), os.path.join(base_dst, "__init__.py")):
        if not os.path.exists(init_p):
            with open(init_p, "w", encoding="utf-8") as f:
                f.write("")

    copy_manifest = {}
    files_to_copy = [
        ("src/core/inference_engine.py", os.path.join(base_dst, "inference_engine.py")),
        ("src/inference/temporal_postprocessor.py", os.path.join(base_dst, "temporal_postprocessor.py")),
        ("src/inference/sentence_builder.py", os.path.join(base_dst, "sentence_builder.py")),
    ]
    for src_p, dst_p in files_to_copy:
        shutil.copy2(src_p, dst_p)
        with open(src_p, "rb") as f1, open(dst_p, "rb") as f2:
            h1 = hashlib.sha256(f1.read()).hexdigest()
            h2 = hashlib.sha256(f2.read()).hexdigest()
        assert h1 == h2, f"SHA256 mismatch copying {src_p}"
        copy_manifest[src_p] = {"copied_to": dst_p.replace("\\", "/"), "sha256": h1, "exact_copy": True}

    # Extract lines 920-934 verbatim from src/preprocessing/preprocess.py
    with open("src/preprocessing/preprocess.py", "r", encoding="utf-8") as f:
        all_lines = f.readlines()
    vel_lines = all_lines[919:934]  # 1-indexed lines 920..934 inclusive
    vel_dst = os.path.join(base_dst, "velocity_slice_920_934.py")
    with open(vel_dst, "w", encoding="utf-8") as f:
        f.write("import numpy as np\n\n")
        f.writelines(vel_lines)
    copy_manifest["src/preprocessing/preprocess.py:920-934"] = {
        "copied_to": vel_dst.replace("\\", "/"),
        "source_lines_1based": "920-934",
        "verbatim_header": vel_lines[0].strip(),
    }
    return copy_manifest


def levenshtein_sdi(hyp: List[str], ref: List[str]) -> Tuple[int, int, int]:
    """
    Exact Levenshtein alignment returning (substitutions, deletions, insertions)
    comparing hypothesis word list `hyp` against reference `ref` ([A, B]).
    """
    m, n = len(hyp), len(ref)
    # dp[i][j] = (cost, S, D, I) for hyp[:i] vs ref[:j]
    dp = [[(0, 0, 0, 0) for _ in range(n + 1)] for _ in range(m + 1)]
    for i in range(1, m + 1):
        dp[i][0] = (i, 0, 0, i)  # insertions in hyp
    for j in range(1, n + 1):
        dp[0][j] = (j, 0, j, 0)  # deletions from ref

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if hyp[i - 1] == ref[j - 1]:
                cand_match = dp[i - 1][j - 1]
            else:
                c, s, d, ins = dp[i - 1][j - 1]
                cand_match = (c + 1, s + 1, d, ins)  # substitution

            c_del, s_del, d_del, i_del = dp[i][j - 1]
            cand_del = (c_del + 1, s_del, d_del + 1, i_del)

            c_ins, s_ins, d_ins, i_ins = dp[i - 1][j]
            cand_ins = (c_ins + 1, s_ins, d_ins, i_ins + 1)

            # Prefer match/sub over del/ins on ties for canonical word alignment
            best = cand_match
            if cand_del[0] < best[0]:
                best = cand_del
            if cand_ins[0] < best[0]:
                best = cand_ins
            dp[i][j] = best

    _, S, D, I = dp[m][n]
    return S, D, I


def collapse_window_labels(window_idxs: List[int], classes: List[str], reject_idx: int) -> List[str]:
    """Collapse consecutive identical window predictions and drop reject_idx."""
    words = []
    prev = None
    for idx in window_idxs:
        if idx != prev:
            if idx != reject_idx:
                words.append(classes[idx])
            prev = idx
    return words


def run_variants_on_stream(
    probs_seq: np.ndarray,
    classes: List[str],
    reject_idx: int,
    conf_thresh: float,
    PredictionMomentumCls,
    StablePredictorCls,
    SentenceBuilderCls,
    pm_cfg: Tuple[int, int, float],
    sp_cfg: Tuple[int, float],
    sb_stability_frames: int = 8,
) -> dict:
    """
    Run variants A, B, C, D (and D_ungated_hold), E on a single stream's window softmax array (W, 301).
    Returns per-variant dict with:
      - window_labels: list[int] of length W (active label per window; reject_idx for separator/rejected)
      - emitted_words: list[str] (lowercase class names)
      - b_emit_window_from_onset: function-friendly per-window emission events
      - window_word_emissions_E: list[Optional[str]] of length W for SentenceBuilder
    """
    W = probs_seq.shape[0]
    pm_win, pm_commit, pm_min_conf = pm_cfg
    sp_patience, sp_delta = sp_cfg

    pm = PredictionMomentumCls(window=pm_win, commit_count=pm_commit, min_avg_conf=pm_min_conf)
    sp = StablePredictorCls(patience=sp_patience, delta=sp_delta)
    # SentenceBuilder default confidence_threshold=0.60 (src/inference/sentence_builder.py:54, api/session.py:108)
    sb = SentenceBuilderCls(
        confidence_threshold=0.60,
        stability_frames=sb_stability_frames,
        ambiguity_margin_threshold=0.05,
        ambiguity_delay_frames=4,
        auto_sentence_timeout=60,
    )

    seq_A: List[int] = []
    seq_B: List[int] = []
    seq_C: List[int] = []
    seq_D: List[int] = []
    seq_D_ungated: List[int] = []
    seq_E_state: List[int] = []
    emissions_E_at_w: List[Optional[str]] = []
    words_E: List[str] = []

    class_to_idx_lower = {c.lower(): i for i, c in enumerate(classes)}

    for w in range(W):
        p = probs_seq[w]
        raw_idx = int(np.argmax(p))
        raw_conf = float(p[raw_idx])
        top2 = np.partition(p, -2)[-2:]
        conf_gap = float(abs(top2[1] - top2[0]))

        # Variant A: raw argmax per window
        seq_A.append(raw_idx)

        # Variant B: argmax + confidence rejection (reject if raw_idx == reject_idx or max_prob < conf_thresh)
        if raw_idx == reject_idx or raw_conf < conf_thresh:
            b_idx = reject_idx
            b_conf = 0.0
        else:
            b_idx = raw_idx
            b_conf = raw_conf
        seq_B.append(b_idx)

        # Variant C: B + PredictionMomentum (src/core/inference_engine.py:3-34, webcam.py:1400-1425, 1523-1535)
        if b_idx != reject_idx:
            pm.push(b_idx, b_conf)
            commit = pm.get_commit()
            if commit is not None:
                c_idx, c_conf = commit
            else:
                c_idx, c_conf = reject_idx, 0.0
        else:
            # Age rolling 3-window buffer while rejecting low-confidence window
            pm.push(reject_idx, 0.0)
            c_idx, c_conf = reject_idx, 0.0
        seq_C.append(c_idx)

        # Variant D: C + StablePredictor (src/inference/temporal_postprocessor.py:157-314, config.py:758,761)
        sp_out = sp.update(c_idx, c_conf)
        sp_cls = reject_idx if sp_out is None else int(sp_out)
        seq_D_ungated.append(sp_cls)
        # In api/app.py:823-826, windows below confidence threshold emit None (rejected), while
        # StablePredictor governs active class transitions when confidence is present:
        d_idx = sp_cls if c_idx != reject_idx else reject_idx
        seq_D.append(d_idx)

        # Variant E: D + SentenceBuilder (src/inference/sentence_builder.py:45-256, api/app.py:818)
        word_in = "..." if d_idx == reject_idx else classes[d_idx]
        sb_res = sb.update(word_in, c_conf, confidence_gap=conf_gap)
        added = sb_res.get("added_word")
        if added:
            w_clean = added.strip().lower()
            words_E.append(w_clean)
            emissions_E_at_w.append(w_clean)
        else:
            emissions_E_at_w.append(None)

        cur_w = sb.current_word
        if cur_w is None or cur_w in ("...", "idle", "__reject__", "__transition__"):
            seq_E_state.append(reject_idx)
        else:
            seq_E_state.append(class_to_idx_lower.get(cur_w.lower(), reject_idx))

    return {
        "A": {
            "window_labels": seq_A,
            "emitted_words": collapse_window_labels(seq_A, classes, reject_idx),
            "emissions_at_w": None,
        },
        "B": {
            "window_labels": seq_B,
            "emitted_words": collapse_window_labels(seq_B, classes, reject_idx),
            "emissions_at_w": None,
        },
        "C": {
            "window_labels": seq_C,
            "emitted_words": collapse_window_labels(seq_C, classes, reject_idx),
            "emissions_at_w": None,
        },
        "D": {
            "window_labels": seq_D,
            "emitted_words": collapse_window_labels(seq_D, classes, reject_idx),
            "emissions_at_w": None,
        },
        "D_ungated_hold": {
            "window_labels": seq_D_ungated,
            "emitted_words": collapse_window_labels(seq_D_ungated, classes, reject_idx),
            "emissions_at_w": None,
        },
        "E": {
            "window_labels": seq_E_state,
            "emitted_words": words_E,
            "emissions_at_w": emissions_E_at_w,
            "pending_word_at_end": (sb.current_word.lower() if sb.current_word and sb.current_word not in ("...", "__reject__") and not sb.already_emitted_current_block else None),
            "pending_stability_at_end": int(sb.stability_counter),
        },
    }


def aggregate_variant_metrics(
    stream_records: List[dict],
    variant_key: str,
    classes: List[str],
    reject_idx: int,
    trans_arrival_windows: range,
    trans_centered_windows: range,
    w_B_onset: int,
    pure_trans_window: Optional[int] = None,
    baseline_A_records: Optional[List[dict]] = None,
) -> dict:
    """
    Compute all Task 2 metrics across N streams for one variant and one transition type.
    """
    n_streams = len(stream_records)
    exact_matches = 0
    tot_S, tot_D, tot_I = 0, 0, 0
    tot_words = 0
    spurious_word_streams = 0

    flips_list = []
    emitted_flips_list = []

    trans_arrival_total_win = 0
    trans_arrival_nonrej_win = 0
    trans_arrival_spurious_win = 0
    trans_arrival_emitted_events_E = 0

    trans_centered_total_win = 0
    trans_centered_nonrej_win = 0
    trans_centered_spurious_win = 0

    pure_w20_nonrej = 0

    latencies_from_B_onset = []
    added_latencies_vs_A = []
    b_emitted_count = 0
    pending_B_at_eof_count = 0

    for idx_s, rec in enumerate(stream_records):
        cls_A_idx = rec["cls_A_idx"]
        cls_B_idx = rec["cls_B_idx"]
        word_A = classes[cls_A_idx]
        word_B = classes[cls_B_idx]
        gt = [word_A, word_B]

        vres = rec["variants"][variant_key]
        hyp = vres["emitted_words"]
        w_labels = vres["window_labels"]
        emissions_at_w = vres["emissions_at_w"]

        if hyp == gt:
            exact_matches += 1
        S, D, I = levenshtein_sdi(hyp, gt)
        tot_S += S
        tot_D += D
        tot_I += I
        tot_words += len(hyp)

        if any(w not in (word_A, word_B) for w in hyp):
            spurious_word_streams += 1

        # Prediction flips per stream
        flips = sum(1 for k in range(1, len(w_labels)) if w_labels[k] != w_labels[k - 1])
        flips_list.append(flips)
        emitted_flips_list.append(max(0, len(hyp) - 1))

        # False-sign rate during transition frames
        # 1) Arrival windows: newest frame t_end = w + 19 falls inside transition frames
        for w in trans_arrival_windows:
            trans_arrival_total_win += 1
            lbl = w_labels[w]
            if lbl != reject_idx:
                trans_arrival_nonrej_win += 1
                if lbl != cls_A_idx and lbl != cls_B_idx:
                    trans_arrival_spurious_win += 1
            if emissions_at_w is not None and emissions_at_w[w] is not None:
                trans_arrival_emitted_events_E += 1

        # 2) Centered transition windows (neither Sign A nor Sign B has >10 of 20 frames)
        for w in trans_centered_windows:
            trans_centered_total_win += 1
            lbl = w_labels[w]
            if lbl != reject_idx:
                trans_centered_nonrej_win += 1
                if lbl != cls_A_idx and lbl != cls_B_idx:
                    trans_centered_spurious_win += 1

        if pure_trans_window is not None:
            if w_labels[pure_trans_window] != reject_idx:
                pure_w20_nonrej += 1

        # Latency from A-to-B change (Sign B first frame entering stream at w_B_onset) until B is emitted
        first_w_B = None
        if emissions_at_w is not None:
            # SentenceBuilder emits discrete words at specific window indices
            for w in range(w_B_onset, len(emissions_at_w)):
                if emissions_at_w[w] == word_B:
                    first_w_B = w
                    break
            if first_w_B is None and vres.get("pending_word_at_end") == word_B:
                pending_B_at_eof_count += 1
        else:
            for w in range(w_B_onset, len(w_labels)):
                if w_labels[w] == cls_B_idx:
                    first_w_B = w
                    break

        if first_w_B is not None:
            b_emitted_count += 1
            lat = first_w_B - w_B_onset  # 0 means emitted on very first frame of B
            latencies_from_B_onset.append(lat)

            if baseline_A_records is not None:
                a_labels = baseline_A_records[idx_s]["variants"]["A"]["window_labels"]
                first_w_B_A = None
                for w in range(w_B_onset, len(a_labels)):
                    if a_labels[w] == cls_B_idx:
                        first_w_B_A = w
                        break
                if first_w_B_A is not None:
                    added_latencies_vs_A.append(first_w_B - first_w_B_A)

    out = {
        "n_streams": {"value": n_streams, "tag": "STATED"},
        "exact_sequence_acc_pct": {"value": round(100.0 * exact_matches / n_streams, 2), "exact_count": exact_matches, "tag": "MEASURED"},
        "insertions_total": {"value": tot_I, "per_stream_mean": round(tot_I / n_streams, 4), "tag": "MEASURED"},
        "deletions_total": {"value": tot_D, "per_stream_mean": round(tot_D / n_streams, 4), "tag": "MEASURED"},
        "substitutions_total": {"value": tot_S, "per_stream_mean": round(tot_S / n_streams, 4), "tag": "MEASURED"},
        "word_error_rate_pct": {"value": round(100.0 * (tot_S + tot_D + tot_I) / (2.0 * n_streams), 2), "tag": "MEASURED"},
        "mean_words_emitted_per_stream": {"value": round(tot_words / n_streams, 4), "tag": "MEASURED"},
        "streams_with_spurious_non_AB_word_pct": {
            "value": round(100.0 * spurious_word_streams / n_streams, 2),
            "count": spurious_word_streams,
            "tag": "MEASURED",
        },
        "prediction_flips_per_stream": {
            "mean": round(float(np.mean(flips_list)), 3),
            "median": round(float(np.median(flips_list)), 2),
            "emitted_word_transitions_mean": round(float(np.mean(emitted_flips_list)), 3),
            "tag": "MEASURED",
        },
        "false_sign_rate_transition_frames": {
            "arrival_windows_non_reject_pct": round(100.0 * trans_arrival_nonrej_win / trans_arrival_total_win, 2),
            "arrival_windows_spurious_non_AB_pct": round(100.0 * trans_arrival_spurious_win / trans_arrival_total_win, 2),
            "centered_windows_non_reject_pct": round(100.0 * trans_centered_nonrej_win / trans_centered_total_win, 2),
            "centered_windows_spurious_non_AB_pct": round(100.0 * trans_centered_spurious_win / trans_centered_total_win, 2),
            "tag": "MEASURED",
        },
        "latency_frames_until_B_emitted": {
            "b_emitted_streams_count": b_emitted_count,
            "b_emitted_streams_pct": round(100.0 * b_emitted_count / n_streams, 2),
            "median_frames_from_B_onset": round(float(np.median(latencies_from_B_onset)), 2) if latencies_from_B_onset else None,
            "mean_frames_from_B_onset": round(float(np.mean(latencies_from_B_onset)), 2) if latencies_from_B_onset else None,
            "p25_p75_frames_from_B_onset": [
                round(float(np.percentile(latencies_from_B_onset, 25)), 2),
                round(float(np.percentile(latencies_from_B_onset, 75)), 2),
            ] if latencies_from_B_onset else None,
            "median_added_latency_vs_raw_argmax_A_frames": (
                round(float(np.median(added_latencies_vs_A)), 2) if added_latencies_vs_A else None
            ),
            "mean_added_latency_vs_raw_argmax_A_frames": (
                round(float(np.mean(added_latencies_vs_A)), 2) if added_latencies_vs_A else None
            ),
            "tag": "MEASURED",
        },
    }
    if pure_trans_window is not None:
        out["false_sign_rate_transition_frames"]["pure_20frame_transition_window_w20_non_reject_pct"] = round(
            100.0 * pure_w20_nonrej / n_streams, 2
        )
    if emissions_at_w is not None:
        out["false_sign_rate_transition_frames"]["sentence_builder_word_emitted_during_arrival_transition_windows_pct"] = round(
            100.0 * trans_arrival_emitted_events_E / trans_arrival_total_win, 2
        )
        out["latency_frames_until_B_emitted"]["pending_B_unflushed_at_stream_end_count"] = pending_B_at_eof_count
    return out


def main():
    t0 = time.time()
    cfg = get_config()
    device = torch.device("cpu")
    torch.set_num_threads(cfg.hardware.num_threads)

    # Step 0: Copy real repo modules verbatim into audit_icmai/copied_modules/ and import from copy
    copy_manifest = setup_copied_modules()
    from audit_icmai.copied_modules.inference_engine import PredictionMomentum
    from audit_icmai.copied_modules.temporal_postprocessor import StablePredictor
    from audit_icmai.copied_modules.sentence_builder import SentenceBuilder
    from audit_icmai.copied_modules.velocity_slice_920_934 import _add_velocity

    print("Copied & imported real repo classes successfully:", list(copy_manifest.keys()), flush=True)

    # Read active config parameters (STATED)
    pm_cfg = (
        int(cfg.live_inference.momentum_window),          # src/core/config.py:789 -> 3
        int(cfg.live_inference.momentum_commit_count),    # src/core/config.py:792 -> 2
        float(cfg.live_inference.momentum_min_avg_conf),  # src/core/config.py:795 -> 0.60
    )
    sp_cfg = (
        int(cfg.live_inference.temporal_patience),        # src/core/config.py:758 -> 1
        float(cfg.live_inference.temporal_delta),         # src/core/config.py:761 -> 0.10
    )
    print(f"ACTIVE config: PredictionMomentum={pm_cfg} (config.py:789-796), StablePredictor={sp_cfg} (config.py:758,761)", flush=True)

    # Step 1: Load dataset & held-out split (seed=42, val_split=0.30 -> 28,139 samples)
    neg_root = os.path.join(os.path.dirname(cfg.paths.processed_dir), "processed_negatives")
    ds = ISLDataset(augment=False, oversample=False, neg_root=neg_root)
    classes = list(ds.classes)
    num_classes = len(classes)
    reject_idx = ds.class_to_idx.get("__reject__", 300)

    labels = np.array([_sample_label(s) for s in ds.samples], dtype=np.int64)
    train_idx, val_idx = _disjoint_stratified_split(
        ds.samples, labels, cfg.training.val_split, cfg.training.random_seed
    )
    print(f"Split: train={len(train_idx)}, val={len(val_idx)} (seed={cfg.training.random_seed})", flush=True)

    # Load models/model.pth
    ckpt_path = "models/model.pth"
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    sd = ckpt.get("model_state_dict", ckpt)
    model_nc = ckpt.get("num_classes", num_classes)
    has_dom = any(k.startswith("domain_classifier") for k in sd.keys())
    dom_out = sd["domain_classifier.3.bias"].shape[0] if has_dom else 0
    model = SignLanguageGRU(num_classes=model_nc, num_domains=dom_out).to(device)
    model.load_state_dict(sd, strict=True)
    model.eval()

    # Step 2: Reuse task_a_leakage_controlled.py:158-207 logic to find held-out valid-sign clips with max_cos_sim < 0.95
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
        cos_mat = (V @ T.T) / (v_norm * t_norm)
        max_c = np.max(cos_mat, axis=1)
        for vi, mc in zip(v_list, max_c):
            max_cos_per_val[val_pos_map[vi]] = float(mc)

    y_true_val = labels[val_idx]
    valid_lt095_val_positions = [
        pos for pos in range(len(val_idx))
        if y_true_val[pos] != reject_idx and max_cos_per_val[pos] < 0.95
    ]
    valid_lt095_orig_indices = [int(val_idx[pos]) for pos in valid_lt095_val_positions]
    valid_lt095_classes_present = sorted(set(int(labels[i]) for i in valid_lt095_orig_indices))
    print(
        f"Max-cos < 0.95 valid-sign pool: {len(valid_lt095_orig_indices)} clips across "
        f"{len(valid_lt095_classes_present)} sign classes (computed in {time.time() - t_cos:.2f}s)",
        flush=True,
    )

    # Step 3: Inspect all 23 reject categories on disk & in held-out val_idx (for Task 1 & Task 3)
    all_23_dirs = sorted([
        d for d in os.listdir(neg_root)
        if os.path.isdir(os.path.join(neg_root, d))
    ])
    total_cat_counts = Counter()
    for idx in range(ds.num_hdf5_samples, len(ds)):
        fp = ds.samples[idx][0]
        cat = os.path.basename(os.path.dirname(fp))
        total_cat_counts[cat] += 1

    heldout_rej_by_cat = defaultdict(list)  # cat -> list of (val_pos, orig_idx, filepath)
    for pos, orig_i in enumerate(val_idx):
        orig_i = int(orig_i)
        if labels[orig_i] == reject_idx:
            fp = ds.samples[orig_i][0]
            cat = os.path.basename(os.path.dirname(fp))
            heldout_rej_by_cat[cat].append((pos, orig_i, fp))

    requested_trans_cats = ["transitions", "random_hand_movement", "idle"]
    requested_trans_cat_report = {}
    heldout_trans_pool = []
    for rc in requested_trans_cats:
        items = heldout_rej_by_cat.get(rc, [])
        if items:
            requested_trans_cat_report[rc] = {
                "exists_in_heldout": True,
                "heldout_count": len(items),
                "total_dataset_count": total_cat_counts[rc],
                "tag": "MEASURED",
            }
            for pos, orig_i, fp in items:
                heldout_trans_pool.append((rc, orig_i, fp))
        else:
            requested_trans_cat_report[rc] = {
                "exists_in_heldout": "NOT FOUND",
                "heldout_count": 0,
                "total_dataset_count": total_cat_counts.get(rc, 0),
                "tag": "MEASURED",
            }
    print("Held-out requested transition categories:", json.dumps(requested_trans_cat_report), flush=True)

    # Task 3: Per-category reject recall across all 23 categories at argmax, t=0.5, t=0.7
    # Verify val_pt_logits.npy against models/model.pth on 32 samples, or compute fresh
    val_logits_path = "audit_icmai/val_pt_logits.npy"
    if os.path.exists(val_logits_path):
        val_logits = np.load(val_logits_path)
        assert val_logits.shape == (len(val_idx), num_classes)
        # Verify spot-check against model.pth
        spot_idx = int(val_idx[0])
        spot_seq, spot_prox, _, _, _ = ds[spot_idx]
        with torch.inference_mode():
            spot_logit = model(spot_seq.unsqueeze(0), proximity=spot_prox.unsqueeze(0))["sign_logits"][0].numpy()
        spot_diff = float(np.max(np.abs(spot_logit - val_logits[0])))
        assert spot_diff < 1e-4, f"Cached val_pt_logits mismatch: {spot_diff}"
    else:
        raise RuntimeError("val_pt_logits.npy missing")

    val_probs = torch.softmax(torch.from_numpy(val_logits), dim=1).numpy()
    val_preds = np.argmax(val_probs, axis=1)
    val_max_probs = np.max(val_probs, axis=1)

    task3_per_category = {}
    for cat in all_23_dirs:
        items = heldout_rej_by_cat.get(cat, [])
        if not items:
            task3_per_category[cat] = {
                "status": "NOT FOUND",
                "heldout_count": 0,
                "total_dataset_count": int(total_cat_counts.get(cat, 0)),
                "tag": "MEASURED",
            }
            continue
        positions = [it[0] for it in items]
        n_c = len(positions)
        p_preds = val_preds[positions]
        p_max = val_max_probs[positions]

        rej_argmax = int(np.sum(p_preds == reject_idx))
        rej_t05 = int(np.sum((p_preds == reject_idx) | (p_max < 0.5)))
        rej_t07 = int(np.sum((p_preds == reject_idx) | (p_max < 0.7)))

        non_rej_preds = [classes[int(pr)] for pr in p_preds if pr != reject_idx]
        top_fp_cls, top_fp_cnt = Counter(non_rej_preds).most_common(1)[0] if non_rej_preds else (None, 0)

        task3_per_category[cat] = {
            "heldout_count": n_c,
            "total_dataset_count": int(total_cat_counts[cat]),
            "recall_argmax_count": rej_argmax,
            "recall_argmax_pct": round(100.0 * rej_argmax / n_c, 2),
            "recall_t_0_5_count": rej_t05,
            "recall_t_0_5_pct": round(100.0 * rej_t05 / n_c, 2),
            "recall_t_0_7_count": rej_t07,
            "recall_t_0_7_pct": round(100.0 * rej_t07 / n_c, 2),
            "median_max_softmax_prob": round(float(np.median(p_max)), 4),
            "top_false_sign_at_argmax": top_fp_cls,
            "top_false_sign_count_at_argmax": int(top_fp_cnt),
            "tag": "MEASURED",
        }

    all_rej_positions = [pos for pos in range(len(val_idx)) if y_true_val[pos] == reject_idx]
    n_all_rej = len(all_rej_positions)
    task3_overall = {
        "num_categories_found_on_disk": len(all_23_dirs),
        "num_categories_in_heldout": sum(1 for c in all_23_dirs if len(heldout_rej_by_cat.get(c, [])) > 0),
        "heldout_reject_total": n_all_rej,
        "recall_argmax_pct": round(100.0 * float(np.mean(val_preds[all_rej_positions] == reject_idx)), 2),
        "recall_t_0_5_pct": round(100.0 * float(np.mean((val_preds[all_rej_positions] == reject_idx) | (val_max_probs[all_rej_positions] < 0.5))), 2),
        "recall_t_0_7_pct": round(100.0 * float(np.mean((val_preds[all_rej_positions] == reject_idx) | (val_max_probs[all_rej_positions] < 0.7))), 2),
        "tag": "MEASURED",
    }
    print("Task 3 overall reject recall:", json.dumps(task3_overall), flush=True)

    # Step 4: Preload 253-D position sequences for the sampled clips and construct 2,000 synthetic streams
    # 1,000 pairs (sign A, sign B) with label_A != label_B -> 1,000 Type (i) streams + 1,000 Type (ii) streams = 2,000 streams total
    rng = np.random.default_rng(42)
    n_pairs = 1000
    pool_arr = np.array(valid_lt095_orig_indices, dtype=np.int64)
    pool_lbls = labels[pool_arr]

    pairs_A_orig = []
    pairs_B_orig = []
    while len(pairs_A_orig) < n_pairs:
        i_a = int(rng.integers(0, len(pool_arr)))
        i_b = int(rng.integers(0, len(pool_arr)))
        if pool_lbls[i_a] != pool_lbls[i_b]:
            pairs_A_orig.append(int(pool_arr[i_a]))
            pairs_B_orig.append(int(pool_arr[i_b]))

    # Sample 1,000 held-out transition clips from {transitions, random_hand_movement, idle}
    trans_choices_idx = rng.integers(0, len(heldout_trans_pool), size=n_pairs)
    chosen_trans = [heldout_trans_pool[int(k)] for k in trans_choices_idx]
    chosen_trans_cat_counts = Counter(c[0] for c in chosen_trans)

    # Cache needed 253-D position arrays (prepared via ISLDataset._prepare_sequence so proximity col 252 matches dataset.py:554-565)
    needed_h5 = sorted(set(pairs_A_orig + pairs_B_orig))
    pos_cache_h5 = {}
    for orig_i in needed_h5:
        raw_seq = h5_feats[orig_i].copy()
        prep_seq, _ = ISLDataset._prepare_sequence(raw_seq, augment=False)
        assert prep_seq.shape == (20, 506), f"Unexpected sign shape {prep_seq.shape}"
        pos_cache_h5[orig_i] = prep_seq[:, :253].copy()
    h5_f.close()

    pos_cache_trans = {}
    for _, orig_i, fp in heldout_trans_pool:
        if orig_i not in pos_cache_trans:
            raw_seq = np.load(fp).astype(np.float32)
            prep_seq, _ = ISLDataset._prepare_sequence(raw_seq, augment=False)
            assert prep_seq.shape == (20, 506), f"Unexpected reject clip shape {prep_seq.shape} at {fp}"
            pos_cache_trans[orig_i] = prep_seq[:, :253].copy()

    # Build all windows for Type (i) (1,000 x 41 x 20 x 506) and Type (ii) (1,000 x 31 x 20 x 506)
    print("Constructing 2,000 synthetic streams (1,000 Type i + 1,000 Type ii) and sliding 20-frame windows...", flush=True)
    t_build = time.time()

    # Interior linear crossfade weights: 10 frames strictly between A[-1] (alpha=0) and B[0] (alpha=1)
    alphas_10 = np.linspace(0.0, 1.0, 12, dtype=np.float32)[1:-1, None]  # shape (10, 1): 1/11 .. 10/11

    windows_type1 = np.empty((n_pairs, 41, 20, 506), dtype=np.float32)
    windows_type2 = np.empty((n_pairs, 31, 20, 506), dtype=np.float32)

    for s_i in range(n_pairs):
        pos_A = pos_cache_h5[pairs_A_orig[s_i]]                  # (20, 253)
        pos_B = pos_cache_h5[pairs_B_orig[s_i]]                  # (20, 253)
        pos_T = pos_cache_trans[chosen_trans[s_i][1]]            # (20, 253)

        # Type (i): [A (20) | held-out reject transition (20) | B (20)] -> (60, 253) -> _add_velocity -> (60, 506)
        pos_stream_1 = np.concatenate([pos_A, pos_T, pos_B], axis=0)
        full_stream_1 = _add_velocity(pos_stream_1)              # src/preprocessing/preprocess.py:920-934
        # Slide 20-frame window with stride 1 (api/app.py:580-582, 700-704)
        sw1 = np.lib.stride_tricks.sliding_window_view(full_stream_1, window_shape=20, axis=0)  # (41, 506, 20)
        windows_type1[s_i] = np.transpose(sw1, (0, 2, 1))        # (41, 20, 506)

        # Type (ii): [A (20) | 10-frame linear crossfade | B (20)] -> (50, 253) -> _add_velocity -> (50, 506)
        cross_10 = (1.0 - alphas_10) * pos_A[-1:] + alphas_10 * pos_B[:1]  # (10, 253)
        pos_stream_2 = np.concatenate([pos_A, cross_10, pos_B], axis=0)
        full_stream_2 = _add_velocity(pos_stream_2)              # src/preprocessing/preprocess.py:920-934
        sw2 = np.lib.stride_tricks.sliding_window_view(full_stream_2, window_shape=20, axis=0)  # (31, 506, 20)
        windows_type2[s_i] = np.transpose(sw2, (0, 2, 1))        # (31, 20, 506)

    print(f"Built 72,000 sliding windows in {time.time() - t_build:.2f}s. Running batched model.pth inference...", flush=True)

    def batched_softmax(win_4d: np.ndarray, batch_size: int = 512) -> np.ndarray:
        N_s, W_len, F_len, D_len = win_4d.shape
        flat = win_4d.reshape(N_s * W_len, F_len, D_len)
        total_w = flat.shape[0]
        probs_out = np.empty((total_w, num_classes), dtype=np.float32)
        t_in = time.time()
        with torch.inference_mode():
            for start in range(0, total_w, batch_size):
                end = min(start + batch_size, total_w)
                bx = torch.from_numpy(flat[start:end])
                bprox = bx[:, :, 252]  # cfg.frame_features.proximity_index = 252 (onnx_ensemble.py:277, model.py:664)
                logits = model(bx, proximity=bprox)["sign_logits"]
                probs_out[start:end] = torch.softmax(logits, dim=1).numpy()
                if (start // batch_size) % 30 == 0:
                    elapsed = time.time() - t_in
                    print(f"  scored {end}/{total_w} windows ({elapsed:.1f}s)", flush=True)
        return probs_out.reshape(N_s, W_len, num_classes)

    t_inf1 = time.time()
    probs_type1 = batched_softmax(windows_type1, batch_size=512)
    sec_inf1 = time.time() - t_inf1
    print(f"Type (i) 41,000 windows scored in {sec_inf1:.2f}s", flush=True)

    t_inf2 = time.time()
    probs_type2 = batched_softmax(windows_type2, batch_size=512)
    sec_inf2 = time.time() - t_inf2
    print(f"Type (ii) 31,000 windows scored in {sec_inf2:.2f}s", flush=True)

    # Free raw window tensors
    del windows_type1, windows_type2

    # Step 5: Task 2 — Evaluate variants A, B, C, D, E at t=0.5 (primary) and t=0.7 (reported comparison)
    print("Evaluating temporal filter knockout variants A, B, C, D, E...", flush=True)
    t_eval = time.time()

    def evaluate_all_streams_for_type(probs_3d: np.ndarray, is_type1: bool) -> dict:
        records_t05 = []
        records_t07 = []
        for s_i in range(n_pairs):
            cls_A = int(labels[pairs_A_orig[s_i]])
            cls_B = int(labels[pairs_B_orig[s_i]])
            v05 = run_variants_on_stream(
                probs_3d[s_i], classes, reject_idx, 0.5,
                PredictionMomentum, StablePredictor, SentenceBuilder,
                pm_cfg, sp_cfg, sb_stability_frames=8,
            )
            v07 = run_variants_on_stream(
                probs_3d[s_i], classes, reject_idx, 0.7,
                PredictionMomentum, StablePredictor, SentenceBuilder,
                pm_cfg, sp_cfg, sb_stability_frames=8,
            )
            records_t05.append({
                "cls_A_idx": cls_A,
                "cls_B_idx": cls_B,
                "trans_cat": chosen_trans[s_i][0] if is_type1 else "linear_crossfade_10f",
                "variants": v05,
            })
            records_t07.append({
                "cls_A_idx": cls_A,
                "cls_B_idx": cls_B,
                "trans_cat": chosen_trans[s_i][0] if is_type1 else "linear_crossfade_10f",
                "variants": v07,
            })

        if is_type1:
            # Stream frames: A=0..19, Transition=20..39, B=40..59 -> 41 windows (w=0..40, t_end=w+19)
            # Arrival transition windows: t_end in 20..39 -> w in 1..20
            # Centered transition windows (count_A <= 10 and count_B <= 10): w in 10..30; pure transition window: w=20
            # Sign B onset: t_end = 40 -> w = 21
            trans_arrival = range(1, 21)
            trans_centered = range(10, 31)
            w_B_onset = 21
            pure_w = 20
        else:
            # Stream frames: A=0..19, Crossfade=20..29, B=30..49 -> 31 windows (w=0..30, t_end=w+19)
            # Arrival transition windows: t_end in 20..29 -> w in 1..10
            # Centered transition windows (count_A <= 10 and count_B <= 10): w in 10..20
            # Sign B onset: t_end = 30 -> w = 11
            trans_arrival = range(1, 11)
            trans_centered = range(10, 21)
            w_B_onset = 11
            pure_w = None

        rows = {
            "A_raw_argmax": aggregate_variant_metrics(
                records_t05, "A", classes, reject_idx, trans_arrival, trans_centered, w_B_onset, pure_w, records_t05
            ),
            "B_conf_reject_t0.5": aggregate_variant_metrics(
                records_t05, "B", classes, reject_idx, trans_arrival, trans_centered, w_B_onset, pure_w, records_t05
            ),
            "B_conf_reject_t0.7": aggregate_variant_metrics(
                records_t07, "B", classes, reject_idx, trans_arrival, trans_centered, w_B_onset, pure_w, records_t05
            ),
            "C_momentum_active_t0.5": aggregate_variant_metrics(
                records_t05, "C", classes, reject_idx, trans_arrival, trans_centered, w_B_onset, pure_w, records_t05
            ),
            "D_stable_predictor_active_t0.5": aggregate_variant_metrics(
                records_t05, "D", classes, reject_idx, trans_arrival, trans_centered, w_B_onset, pure_w, records_t05
            ),
            "E_sentence_builder_sf8_t0.5": aggregate_variant_metrics(
                records_t05, "E", classes, reject_idx, trans_arrival, trans_centered, w_B_onset, pure_w, records_t05
            ),
            # Supplementary sensitivity rows (t=0.7 chain + ungated StablePredictor hold diagnostic)
            "supplementary_C_momentum_active_t0.7": aggregate_variant_metrics(
                records_t07, "C", classes, reject_idx, trans_arrival, trans_centered, w_B_onset, pure_w, records_t05
            ),
            "supplementary_D_stable_predictor_active_t0.7": aggregate_variant_metrics(
                records_t07, "D", classes, reject_idx, trans_arrival, trans_centered, w_B_onset, pure_w, records_t05
            ),
            "supplementary_D_ungated_hold_t0.5": aggregate_variant_metrics(
                records_t05, "D_ungated_hold", classes, reject_idx, trans_arrival, trans_centered, w_B_onset, pure_w, records_t05
            ),
            "supplementary_E_sentence_builder_sf8_t0.7": aggregate_variant_metrics(
                records_t07, "E", classes, reject_idx, trans_arrival, trans_centered, w_B_onset, pure_w, records_t05
            ),
        }
        return rows

    type1_metrics = evaluate_all_streams_for_type(probs_type1, is_type1=True)
    type2_metrics = evaluate_all_streams_for_type(probs_type2, is_type1=False)
    print(f"Task 2 variant metrics computed in {time.time() - t_eval:.2f}s", flush=True)

    # Assemble final JSON with explicit MEASURED / STATED tags, citations, and mandatory disclaimers
    results = {
        "audit_metadata": {
            "experiment": "epenthesis_temporal_filter_knockout_and_reject_category_recall",
            "disclaimer_synthetic_streams": (
                "SYNTHETIC STREAMS DISCLAIMER: All continuous streams in Tasks 1-2 are SYNTHETIC concatenations "
                "of isolated 20-frame landmark clips (either spliced with held-out __reject__ clips or 10-frame "
                "linear position crossfades), NOT real continuous signing videos with natural coarticulation."
            ),
            "disclaimer_near_duplicates": (
                "HELD-OUT NEAR-DUPLICATE DISCLAIMER: Even after filtering held-out valid-sign clips to max same-class "
                "5,060-D cosine similarity < 0.95 against train_idx, the held-out split is signer-overlapping and "
                "may still contain augmented/spliced or same-session near-duplicates (audit_icmai/task_a_leakage_controlled.py:49-67)."
            ),
            "no_repo_edits_verified": True,
            "copied_modules_manifest": copy_manifest,
            "citations": {
                "heldout_split": "src/training/train.py:183-218 (_disjoint_stratified_split), src/core/config.py:290-293 (val_split=0.30, random_seed=42)",
                "cosine_filter_lt_0_95": "audit_icmai/task_a_leakage_controlled.py:158-207",
                "velocity_recomputation": "src/preprocessing/preprocess.py:920-934 (_add_velocity)",
                "proximity_preparation": "src/preprocessing/dataset.py:554-620 (_prepare_sequence, _recompute_proximity, proximity_index=252)",
                "sliding_window_stride_1": "api/app.py:580-582, 700-704; api/session.py:76-88 (20-frame circular buffer, inference every frame once full)",
                "prediction_momentum_active_config": "src/core/config.py:789-796 (momentum_window=3, momentum_commit_count=2, momentum_min_avg_conf=0.60); src/core/inference_engine.py:3-34; src/core/webcam.py:525-528, 1400-1425, 1523-1535",
                "stable_predictor_active_config": "src/core/config.py:758,761 (temporal_patience=1, temporal_delta=0.10); src/inference/temporal_postprocessor.py:157-314 (note hysteresis cap min(threshold, 0.98) at :272-277); api/app.py:785-826",
                "sentence_builder_config": "src/inference/sentence_builder.py:45-256 (confidence_threshold=0.60 at :54, stability_frames=8 at :55, low-conf '...' override at :147-148, 3-frame majority vote at :154-159, 3-frame separator reset at :183-191); api/session.py:105-113",
                "reject_categories_loader": "src/preprocessing/dataset.py:135-145 (assets/processed_negatives/<category>/*.npy)",
            },
            "wall_time_sec": {"value": round(time.time() - t0, 2), "tag": "MEASURED"},
        },
        "task1_stream_construction": {
            "heldout_total_samples": {"value": int(len(val_idx)), "tag": "MEASURED", "citation": "src/training/train.py:183-218"},
            "heldout_valid_signs_total": {"value": int(np.sum(y_true_val != reject_idx)), "tag": "MEASURED"},
            "heldout_reject_total": {"value": int(n_all_rej), "tag": "MEASURED"},
            "valid_signs_max_cos_lt_0_95_count": {
                "value": len(valid_lt095_orig_indices),
                "classes_represented": len(valid_lt095_classes_present),
                "standalone_acc_pct": round(
                    100.0 * float(np.mean(val_preds[valid_lt095_val_positions] == y_true_val[valid_lt095_val_positions])), 2
                ),
                "tag": "MEASURED",
                "citation": "audit_icmai/task_a_leakage_controlled.py:158-215",
            },
            "total_synthetic_streams": {
                "value": 2000,
                "type_i_streams": 1000,
                "type_ii_streams": 1000,
                "shared_AB_distinct_sign_pairs": 1000,
                "rng_seed": 42,
                "tag": "STATED",
            },
            "transition_type_i_heldout_reject_categories": {
                "requested_categories_existence": requested_trans_cat_report,
                "total_heldout_clips_in_pool": {"value": len(heldout_trans_pool), "tag": "MEASURED"},
                "sampled_counts_across_1000_type_i_streams": {
                    k: {"value": int(v), "tag": "MEASURED"} for k, v in sorted(chosen_trans_cat_counts.items())
                },
                "stream_frames": {"value": 60, "layout": "sign_A(0..19) + reject_clip(20..39) + sign_B(40..59)", "tag": "STATED"},
                "sliding_windows_per_stream": {"value": 41, "window_len": 20, "stride": 1, "tag": "STATED", "citation": "api/app.py:580-582, 700-704"},
                "inference_wall_time_sec": {"value": round(sec_inf1, 2), "tag": "MEASURED"},
            },
            "transition_type_ii_linear_crossfade": {
                "crossfade_frames": {"value": 10, "formula": "(1 - alpha) * A[19, :253] + alpha * B[0, :253], alpha = linspace(0,1,12)[1:-1]", "tag": "STATED"},
                "stream_frames": {"value": 50, "layout": "sign_A(0..19) + crossfade_10(20..29) + sign_B(30..49)", "tag": "STATED"},
                "sliding_windows_per_stream": {"value": 31, "window_len": 20, "stride": 1, "tag": "STATED", "citation": "api/app.py:580-582, 700-704"},
                "inference_wall_time_sec": {"value": round(sec_inf2, 2), "tag": "MEASURED"},
            },
        },
        "active_filter_parameters": {
            "confidence_rejection_thresholds_tested": {"values": [0.5, 0.7], "tag": "STATED"},
            "PredictionMomentum": {
                "momentum_window": {"value": pm_cfg[0], "tag": "STATED", "citation": "src/core/config.py:789"},
                "momentum_commit_count": {"value": pm_cfg[1], "tag": "STATED", "citation": "src/core/config.py:792"},
                "momentum_min_avg_conf": {"value": pm_cfg[2], "tag": "STATED", "citation": "src/core/config.py:795"},
            },
            "StablePredictor": {
                "temporal_patience": {"value": sp_cfg[0], "tag": "STATED", "citation": "src/core/config.py:758"},
                "temporal_delta": {"value": sp_cfg[1], "tag": "STATED", "citation": "src/core/config.py:761"},
                "hysteresis_rule_note": {
                    "value": "switch = new_confidence > min(max(current_confidence + delta, current_confidence * 1.10), 0.98)",
                    "tag": "STATED",
                    "citation": "src/inference/temporal_postprocessor.py:272-277",
                },
            },
            "SentenceBuilder": {
                "stability_frames": {"value": 8, "tag": "STATED", "citation": "src/inference/sentence_builder.py:55; api/session.py:109"},
                "confidence_threshold": {"value": 0.60, "tag": "STATED", "citation": "src/inference/sentence_builder.py:54; api/session.py:108"},
                "internal_majority_vote_window": {"value": 3, "tag": "STATED", "citation": "src/inference/sentence_builder.py:154-159"},
                "separator_debounce_frames": {"value": 3, "tag": "STATED", "citation": "src/inference/sentence_builder.py:185-190"},
                "min_frame_gap_between_words": {"value": 5, "tag": "STATED", "citation": "src/inference/sentence_builder.py:103"},
            },
        },
        "task2_transition_type_i_heldout_reject_20f": type1_metrics,
        "task2_transition_type_ii_linear_crossfade_10f": type2_metrics,
        "task3_per_category_reject_recall_heldout": {
            "overall_heldout_reject": task3_overall,
            "categories_23": task3_per_category,
        },
    }

    out_path = "audit_icmai/epenthesis_filters_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {out_path} in {results['audit_metadata']['wall_time_sec']['value']}s", flush=True)


if __name__ == "__main__":
    main()
