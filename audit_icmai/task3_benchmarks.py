"""
Task 3 Efficiency & Accuracy Benchmark Script for ICMAI-MAC 2026 (Abstract ID 116).
Read-only audit (no existing code modified).
Outputs:
  - audit_icmai/task3_results.json
  - audit_icmai/figures/per_stage_latency.png
"""
import os
import sys
import io
import json
import time
import platform
import subprocess
from collections import deque

import cv2
import psutil
import numpy as np
import torch
import onnxruntime as ort
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.getcwd())
from src.core.config import get_config
from src.preprocessing.dataset import ISLDataset
from src.training.train import _disjoint_stratified_split, _sample_label
from src.training.model import SignLanguageGRU
from src.preprocessing.preprocess import create_landmarker, create_face_landmarker, extract_landmarks_with_face_relative
from src.core.inference_engine import PredictionMomentum
from src.inference.temporal_postprocessor import ConfidenceSmoother

os.makedirs("audit_icmai/figures", exist_ok=True)


def get_cpu_name():
    try:
        out = subprocess.check_output(
            ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
            text=True, timeout=5
        ).strip()
        if out:
            return out
    except Exception:
        pass
    return platform.processor()


def summarize_latencies(times_ms):
    arr = np.asarray(times_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    return {
        "n": int(len(arr)),
        "mean_ms": round(mean_ms, 4),
        "median_ms": round(float(np.median(arr)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "p99_ms": round(float(np.percentile(arr, 99)), 4),
        "std_ms": round(float(np.std(arr)), 4),
        "min_ms": round(float(np.min(arr)), 4),
        "fps_from_mean": round(1000.0 / mean_ms, 2) if mean_ms > 0 else 0.0,
    }


def find_sample_video_frame(dataset_dir):
    if os.path.isdir(dataset_dir):
        for root, _, files in os.walk(dataset_dir):
            for fn in files:
                if fn.lower().endswith((".mp4", ".mov", ".avi", ".mkv")):
                    cap = cv2.VideoCapture(os.path.join(root, fn))
                    ok, frame = cap.read()
                    # Try grabbing a middle frame where hands are visible
                    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                    if total > 10:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, total // 2)
                        ok2, f2 = cap.read()
                        if ok2 and f2 is not None:
                            frame = f2
                    cap.release()
                    if ok and frame is not None:
                        return cv2.resize(frame, (640, 480)), os.path.join(root, fn)
    return np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8), "synthetic_640x480"


def main():
    t0 = time.time()
    cfg = get_config()
    device = torch.device("cpu")
    torch.set_num_threads(cfg.hardware.num_threads)

    # 1. Hardware & environment specs
    vm = psutil.virtual_memory()
    sys_info = {
        "cpu_model": get_cpu_name(),
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": psutil.cpu_count(logical=True),
        "ram_total_gb": round(vm.total / (1024 ** 3), 2),
        "os": f"{platform.system()} {platform.release()} ({platform.version()})",
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "onnxruntime_version": ort.__version__,
        "ort_providers": ort.get_available_providers(),
        "cfg_num_threads": cfg.hardware.num_threads,
        "torch_num_threads": torch.get_num_threads(),
    }
    print("System Info:", json.dumps(sys_info, indent=2))

    # 2. Model file sizes & parameter / checkpoint breakdown
    pth_path = os.path.join("models", "model.pth")
    onnx_fp32_path = os.path.join("models", "model.onnx")
    onnx_fp32_data_path = os.path.join("models", "model.onnx.data")
    onnx_int8_path = os.path.join("models", "model_int8.onnx")

    pth_bytes = os.path.getsize(pth_path)
    onnx_fp32_graph_bytes = os.path.getsize(onnx_fp32_path)
    onnx_fp32_data_bytes = os.path.getsize(onnx_fp32_data_path) if os.path.exists(onnx_fp32_data_path) else 0
    onnx_fp32_total_bytes = onnx_fp32_graph_bytes + onnx_fp32_data_bytes
    onnx_int8_bytes = os.path.getsize(onnx_int8_path)

    ckpt = torch.load(pth_path, map_location=device, weights_only=False)
    state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    model_nc = ckpt.get("num_classes", 301)

    # Measure serialized size of model_state_dict alone vs optimizer_state_dict
    buf_weights = io.BytesIO()
    torch.save(state_dict, buf_weights)
    weights_only_pth_bytes = buf_weights.tell()

    opt_bytes = 0
    if "optimizer_state_dict" in ckpt:
        buf_opt = io.BytesIO()
        torch.save(ckpt["optimizer_state_dict"], buf_opt)
        opt_bytes = buf_opt.tell()

    has_dom = any(k.startswith("domain_classifier") for k in state_dict.keys())
    num_dom = state_dict["domain_classifier.3.bias"].shape[0] if has_dom else 0
    pt_model = SignLanguageGRU(num_classes=model_nc, num_domains=num_dom).to(device)
    pt_model.load_state_dict(state_dict, strict=True)
    pt_model.eval()

    total_params = sum(p.numel() for p in pt_model.parameters())
    fp32_param_bytes = sum(p.numel() * p.element_size() for p in pt_model.parameters())
    int8_theoretical_param_bytes = total_params  # 1 byte per param

    size_audit = {
        "pytorch_ckpt_total_bytes": pth_bytes,
        "pytorch_ckpt_total_mb": round(pth_bytes / (1024 ** 2), 3),
        "pytorch_weights_only_bytes": weights_only_pth_bytes,
        "pytorch_weights_only_mb": round(weights_only_pth_bytes / (1024 ** 2), 3),
        "pytorch_optimizer_state_bytes": opt_bytes,
        "pytorch_optimizer_state_mb": round(opt_bytes / (1024 ** 2), 3),
        "onnx_fp32_graph_bytes": onnx_fp32_graph_bytes,
        "onnx_fp32_data_bytes": onnx_fp32_data_bytes,
        "onnx_fp32_total_bytes": onnx_fp32_total_bytes,
        "onnx_fp32_total_mb": round(onnx_fp32_total_bytes / (1024 ** 2), 3),
        "onnx_int8_bytes": onnx_int8_bytes,
        "onnx_int8_mb": round(onnx_int8_bytes / (1024 ** 2), 3),
        "total_parameters": int(total_params),
        "fp32_raw_param_bytes": int(fp32_param_bytes),
        "fp32_raw_param_mb": round(fp32_param_bytes / (1024 ** 2), 3),
        "int8_theoretical_param_mb": round(int8_theoretical_param_bytes / (1024 ** 2), 3),
        "reduction_int8_vs_pth_ckpt_pct": round(100.0 * (1.0 - onnx_int8_bytes / pth_bytes), 2),
        "reduction_int8_vs_pth_weights_only_pct": round(100.0 * (1.0 - onnx_int8_bytes / weights_only_pth_bytes), 2),
        "reduction_int8_vs_onnx_fp32_total_pct": round(100.0 * (1.0 - onnx_int8_bytes / onnx_fp32_total_bytes), 2),
        "reduction_onnx_fp32_vs_pth_ckpt_pct": round(100.0 * (1.0 - onnx_fp32_total_bytes / pth_bytes), 2),
    }
    print("Size Audit:", json.dumps(size_audit, indent=2))

    # 3. Benchmark latency (>=1000 iterations after 50 warm-up runs)
    dummy_seq_np = np.random.randn(1, 20, 506).astype(np.float32)
    dummy_prox_np = np.random.rand(1, 20).astype(np.float32)
    dummy_seq_pt = torch.from_numpy(dummy_seq_np)
    dummy_prox_pt = torch.from_numpy(dummy_prox_np)

    N_WARMUP = 50
    N_ITERS = 1000

    # PyTorch CPU (default configured threads)
    with torch.no_grad():
        for _ in range(N_WARMUP):
            _ = pt_model(dummy_seq_pt, proximity=dummy_prox_pt)
        pt_times = []
        for _ in range(N_ITERS):
            ts = time.perf_counter()
            _ = pt_model(dummy_seq_pt, proximity=dummy_prox_pt)
            pt_times.append((time.perf_counter() - ts) * 1000.0)
    pt_stats = summarize_latencies(pt_times)

    # PyTorch CPU (1 thread, for comparison)
    torch.set_num_threads(1)
    with torch.no_grad():
        for _ in range(N_WARMUP):
            _ = pt_model(dummy_seq_pt, proximity=dummy_prox_pt)
        pt_1t_times = []
        for _ in range(N_ITERS):
            ts = time.perf_counter()
            _ = pt_model(dummy_seq_pt, proximity=dummy_prox_pt)
            pt_1t_times.append((time.perf_counter() - ts) * 1000.0)
    pt_1t_stats = summarize_latencies(pt_1t_times)
    torch.set_num_threads(cfg.hardware.num_threads)

    # Helper to benchmark ORT session with given intra_op_num_threads
    def bench_ort(model_path, intra_threads, inter_threads=1):
        so = ort.SessionOptions()
        so.intra_op_num_threads = intra_threads
        so.inter_op_num_threads = inter_threads
        sess = ort.InferenceSession(model_path, sess_options=so, providers=["CPUExecutionProvider"])
        in_names = [inp.name for inp in sess.get_inputs()]
        in_shapes = [inp.shape for inp in sess.get_inputs()]
        feeds = {"input_seq": dummy_seq_np}
        if "proximity" in in_names:
            feeds["proximity"] = dummy_prox_np
        for _ in range(N_WARMUP):
            _ = sess.run(None, feeds)
        times = []
        for _ in range(N_ITERS):
            ts = time.perf_counter()
            _ = sess.run(None, feeds)
            times.append((time.perf_counter() - ts) * 1000.0)
        return sess, summarize_latencies(times), in_names, in_shapes

    # Default ORT (intra=0 -> ORT auto) and intra=1
    sess_fp32_auto, fp32_auto_stats, fp32_in_names, fp32_in_shapes = bench_ort(onnx_fp32_path, 0)
    _, fp32_1t_stats, _, _ = bench_ort(onnx_fp32_path, 1)
    sess_int8_auto, int8_auto_stats, int8_in_names, int8_in_shapes = bench_ort(onnx_int8_path, 0)
    _, int8_1t_stats, _, _ = bench_ort(onnx_int8_path, 1)

    latency_bench = {
        "warmup_iters": N_WARMUP,
        "timed_iters": N_ITERS,
        "pytorch_cfg_threads": pt_stats,
        "pytorch_1_thread": pt_1t_stats,
        "onnx_fp32_ort_auto": fp32_auto_stats,
        "onnx_fp32_1_thread": fp32_1t_stats,
        "onnx_int8_ort_auto": int8_auto_stats,
        "onnx_int8_1_thread": int8_1t_stats,
        "fp32_inputs": dict(zip(fp32_in_names, [str(s) for s in fp32_in_shapes])),
        "int8_inputs": dict(zip(int8_in_names, [str(s) for s in int8_in_shapes])),
        "speedup_fp32_auto_vs_pt_cfg": round(pt_stats["mean_ms"] / fp32_auto_stats["mean_ms"], 2),
        "speedup_int8_auto_vs_pt_cfg": round(pt_stats["mean_ms"] / int8_auto_stats["mean_ms"], 2),
        "speedup_fp32_1t_vs_pt_1t": round(pt_1t_stats["mean_ms"] / fp32_1t_stats["mean_ms"], 2),
        "speedup_int8_1t_vs_pt_1t": round(pt_1t_stats["mean_ms"] / int8_1t_stats["mean_ms"], 2),
    }
    print("Latency Bench:", json.dumps(latency_bench, indent=2))

    # 4. Per-stage latency measurement (real 640x480 frame)
    frame_bgr, frame_src = find_sample_video_frame(cfg.paths.dataset_dir)
    print(f"Per-stage frame source: {frame_src}")
    landmarker = create_landmarker(for_webcam=False, force_image_mode=True)
    face_landmarker = create_face_landmarker(for_webcam=False)

    # Warmup MediaPipe
    import mediapipe as mp
    from src.shared.feature_extractor import build_single_frame_features, LANDMARK_DIM, NUM_COORDS

    for _ in range(5):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        _ = landmarker.detect(mp_img)
        if face_landmarker is not None:
            _ = face_landmarker.detect(mp_img)

    N_STAGE_MP = 100
    t_hand_mp = []
    t_face_mp = []
    t_norm = []
    t_buf = []
    t_post = []

    buf = deque(maxlen=20)
    for _ in range(20):
        buf.append(np.zeros(253, dtype=np.float32))
    smoother = ConfidenceSmoother(window_size=cfg.live_inference.temporal_window_size, decay_factor=cfg.live_inference.temporal_decay_factor)
    momentum = PredictionMomentum(window=cfg.live_inference.momentum_window, commit_count=cfg.live_inference.momentum_commit_count, min_avg_conf=cfg.live_inference.momentum_min_avg_conf)

    last_hand_res = None
    last_face_lms = None
    for _ in range(N_STAGE_MP):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts = time.perf_counter()
        last_hand_res = landmarker.detect(mp_img)
        t_hand_mp.append((time.perf_counter() - ts) * 1000.0)

        if face_landmarker is not None:
            ts = time.perf_counter()
            fres = face_landmarker.detect(mp_img)
            last_face_lms = fres.face_landmarks[0] if fres.face_landmarks else None
            t_face_mp.append((time.perf_counter() - ts) * 1000.0)

    landmarker.close()
    if face_landmarker is not None:
        face_landmarker.close()

    # Measure normalization + feature vector construction (1000 iters)
    for _ in range(1000):
        ts = time.perf_counter()
        left_raw = np.zeros(LANDMARK_DIM, dtype=np.float32)
        right_raw = np.zeros(LANDMARK_DIM, dtype=np.float32)
        if last_hand_res is not None:
            for hand, hlist in zip(last_hand_res.hand_landmarks, last_hand_res.handedness):
                target = left_raw if hlist[0].display_name == "Left" else right_raw
                for idx_lm, lm in enumerate(hand):
                    b = idx_lm * NUM_COORDS
                    target[b] = lm.x
                    target[b + 1] = lm.y
                    target[b + 2] = lm.z
        face_raw = None
        if last_face_lms is not None and len(last_face_lms) > 263:
            face_raw = np.zeros(264 * NUM_COORDS, dtype=np.float32)
            for fidx in (1, 33, 263):
                b = fidx * NUM_COORDS
                face_raw[b] = last_face_lms[fidx].x
                face_raw[b + 1] = last_face_lms[fidx].y
                face_raw[b + 2] = last_face_lms[fidx].z
        vec253 = build_single_frame_features(left_raw, right_raw, face_raw)
        t_norm.append((time.perf_counter() - ts) * 1000.0)

        # Ring buffer + velocity (506-D window)
        ts = time.perf_counter()
        buf.append(vec253)
        pos_seq = np.asarray(buf, dtype=np.float32)
        vel_seq = np.zeros_like(pos_seq)
        vel_seq[1:] = pos_seq[1:] - pos_seq[:-1]
        seq506 = np.concatenate([pos_seq, vel_seq], axis=1)[None, :, :]
        prox_arr = pos_seq[:, -1][None, :]
        t_buf.append((time.perf_counter() - ts) * 1000.0)

    # Measure post-processing (1000 iters)
    dummy_probs = np.random.dirichlet(np.ones(301)).astype(np.float32)
    for _ in range(1000):
        ts = time.perf_counter()
        sm = smoother.update(dummy_probs)
        pred_i = int(np.argmax(sm))
        conf_v = float(sm[pred_i])
        momentum.push(pred_i, conf_v)
        _ = momentum.get_commit()
        t_post.append((time.perf_counter() - ts) * 1000.0)

    hand_mp_stats = summarize_latencies(t_hand_mp)
    face_mp_stats = summarize_latencies(t_face_mp) if t_face_mp else {"mean_ms": 0.0, "median_ms": 0.0, "p95_ms": 0.0}
    norm_stats = summarize_latencies(t_norm)
    buf_stats = summarize_latencies(t_buf)
    post_stats = summarize_latencies(t_post)

    # Note: in live webcam config, hand runs every 5 frames & face every 5 frames (or every frame if uncached)
    total_every_frame_fp32 = hand_mp_stats["mean_ms"] + face_mp_stats["mean_ms"] + norm_stats["mean_ms"] + buf_stats["mean_ms"] + fp32_auto_stats["mean_ms"] + post_stats["mean_ms"]
    total_every_frame_int8 = hand_mp_stats["mean_ms"] + face_mp_stats["mean_ms"] + norm_stats["mean_ms"] + buf_stats["mean_ms"] + int8_auto_stats["mean_ms"] + post_stats["mean_ms"]
    total_amortized_fp32 = (hand_mp_stats["mean_ms"] / 5.0) + (face_mp_stats["mean_ms"] / 5.0) + norm_stats["mean_ms"] + buf_stats["mean_ms"] + fp32_auto_stats["mean_ms"] + post_stats["mean_ms"]

    per_stage = {
        "frame_source": frame_src,
        "mediapipe_hand_every_frame": hand_mp_stats,
        "mediapipe_face_every_frame": face_mp_stats,
        "normalization_and_253d": norm_stats,
        "ring_buffer_and_velocity_506d": buf_stats,
        "onnx_fp32_inference": fp32_auto_stats,
        "onnx_int8_inference": int8_auto_stats,
        "postprocessing_smoother_momentum": post_stats,
        "total_ms_every_frame_fp32": round(total_every_frame_fp32, 3),
        "total_ms_every_frame_int8": round(total_every_frame_int8, 3),
        "total_ms_cached_1in5_fp32": round(total_amortized_fp32, 3),
    }
    print("Per-Stage Latency:", json.dumps(per_stage, indent=2))

    # Plot per-stage latency bar chart (2 panels: full pipeline with MediaPipe + core backend without MediaPipe)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    stages_full = [
        "MediaPipe Hand\n(every frame)",
        "MediaPipe Face\n(every frame)",
        "Norm + 253-D",
        "Buffer + Vel\n(506-D)",
        "ONNX FP32\nInference",
        "ONNX INT8\nInference",
        "Post-proc\n(Smooth+Mom)",
    ]
    vals_full = [
        hand_mp_stats["mean_ms"],
        face_mp_stats["mean_ms"],
        norm_stats["mean_ms"],
        buf_stats["mean_ms"],
        fp32_auto_stats["mean_ms"],
        int8_auto_stats["mean_ms"],
        post_stats["mean_ms"],
    ]
    colors_full = ["#4C72B0", "#55A868", "#8172B2", "#CCB974", "#64B5CD", "#DD8452", "#C44E52"]
    bars0 = axes[0].barh(stages_full, vals_full, color=colors_full)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Mean Latency (ms)")
    axes[0].set_title(f"Per-Stage Latency (Full Pipeline)\nTotal (FP32, uncached MP): {total_every_frame_fp32:.1f} ms")
    for bar, v in zip(bars0, vals_full):
        axes[0].text(v + max(vals_full) * 0.015, bar.get_y() + bar.get_height() / 2, f"{v:.3f} ms", va="center", fontsize=8)
    axes[0].set_xlim(0, max(vals_full) * 1.25)

    # Panel 2: Model Inference Comparison (PyTorch vs ONNX FP32 vs ONNX INT8)
    models_lbl = [
        f"PyTorch FP32\n({cfg.hardware.num_threads} threads)",
        "PyTorch FP32\n(1 thread)",
        "ONNX INT8\n(ORT auto)",
        "ONNX INT8\n(1 thread)",
        "ONNX FP32\n(ORT auto)",
        "ONNX FP32\n(1 thread)",
    ]
    models_mean = [
        pt_stats["mean_ms"],
        pt_1t_stats["mean_ms"],
        int8_auto_stats["mean_ms"],
        int8_1t_stats["mean_ms"],
        fp32_auto_stats["mean_ms"],
        fp32_1t_stats["mean_ms"],
    ]
    models_p95 = [
        pt_stats["p95_ms"],
        pt_1t_stats["p95_ms"],
        int8_auto_stats["p95_ms"],
        int8_1t_stats["p95_ms"],
        fp32_auto_stats["p95_ms"],
        fp32_1t_stats["p95_ms"],
    ]
    y_pos = np.arange(len(models_lbl))
    h = 0.36
    b1 = axes[1].barh(y_pos - h / 2, models_mean, height=h, label="Mean (ms)", color="#4C72B0")
    b2 = axes[1].barh(y_pos + h / 2, models_p95, height=h, label="P95 (ms)", color="#DD8452")
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(models_lbl, fontsize=8)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Latency per 20-frame window (ms, N=1000)")
    axes[1].set_title("Core Model Inference: PyTorch vs ONNX FP32 vs INT8")
    axes[1].legend(loc="lower right", fontsize=8)
    for bar, v in zip(b1, models_mean):
        axes[1].text(v + max(models_p95) * 0.015, bar.get_y() + bar.get_height() / 2, f"{v:.2f}", va="center", fontsize=7.5)
    for bar, v in zip(b2, models_p95):
        axes[1].text(v + max(models_p95) * 0.015, bar.get_y() + bar.get_height() / 2, f"{v:.2f}", va="center", fontsize=7.5)
    axes[1].set_xlim(0, max(models_p95) * 1.22)

    plt.tight_layout()
    plt.savefig("audit_icmai/figures/per_stage_latency.png", dpi=180)
    plt.close()

    # 5. Accuracy of ONNX FP32 vs ONNX INT8 on the EXACT SAME 28,139 held-out val split
    neg_root = os.path.join(os.path.dirname(cfg.paths.processed_dir), "processed_negatives")
    ds = ISLDataset(augment=False, oversample=False, neg_root=neg_root)
    labels = np.array([_sample_label(s) for s in ds.samples], dtype=np.int64)
    reject_idx = ds.class_to_idx.get("__reject__", -1)
    _, val_idx = _disjoint_stratified_split(ds.samples, labels, cfg.training.val_split, cfg.training.random_seed)

    # Check if dynamic batch is supported by testing batch=64
    test_b = np.zeros((4, 20, 506), dtype=np.float32)
    test_p = np.zeros((4, 20), dtype=np.float32)
    try:
        _ = sess_fp32_auto.run(None, {"input_seq": test_b, "proximity": test_p})
        fp32_batch = 64
    except Exception:
        fp32_batch = 1
    try:
        _ = sess_int8_auto.run(None, {"input_seq": test_b, "proximity": test_p})
        int8_batch = 64
    except Exception:
        int8_batch = 1
    print(f"ONNX batch support: FP32={fp32_batch}, INT8={int8_batch}")

    from torch.utils.data import DataLoader, Subset

    def eval_onnx(sess, batch_sz, name):
        loader = DataLoader(Subset(ds, val_idx.tolist()), batch_size=batch_sz, shuffle=False, num_workers=0)
        yt_l, yp_l = [], []
        ts = time.time()
        for seqs, prox, lbls, _, _ in loader:
            out = sess.run(None, {"input_seq": seqs.numpy().astype(np.float32), "proximity": prox.numpy().astype(np.float32)})[0]
            preds = np.argmax(out, axis=1)
            yt_l.append(lbls.numpy())
            yp_l.append(preds)
        yt = np.concatenate(yt_l)
        yp = np.concatenate(yp_l)
        elapsed = time.time() - ts
        acc_all = float(accuracy_score(yt, yp))
        sign_m = (yt != reject_idx)
        acc_300 = float(accuracy_score(yt[sign_m], yp[sign_m]))
        mp, mr, mf1, _ = precision_recall_fscore_support(yt, yp, labels=np.arange(len(ds.classes)), average="macro", zero_division=0)
        tp = int(np.sum((yt == reject_idx) & (yp == reject_idx)))
        fp = int(np.sum((yt != reject_idx) & (yp == reject_idx)))
        fn = int(np.sum((yt == reject_idx) & (yp != reject_idx)))
        rp = float(tp / (tp + fp)) if (tp + fp) else 0.0
        rr = float(tp / (tp + fn)) if (tp + fn) else 0.0
        rf1 = float(2 * rp * rr / (rp + rr)) if (rp + rr) else 0.0
        print(f"[{name}] done in {elapsed:.1f}s | Acc301={acc_all*100:.2f}% | Acc300={acc_300*100:.2f}% | MacroF1={mf1*100:.2f}% | Rej P/R/F1={rp*100:.1f}/{rr*100:.1f}/{rf1*100:.1f}")
        return yt, yp, {
            "overall_acc_301": acc_all,
            "signs_only_acc_300": acc_300,
            "macro_precision_301": float(mp),
            "macro_recall_301": float(mr),
            "macro_f1_301": float(mf1),
            "reject_precision": rp,
            "reject_recall": rr,
            "reject_f1": rf1,
            "reject_tp": tp,
            "reject_fp": fp,
            "reject_fn": fn,
            "eval_sec": round(elapsed, 2),
        }

    yt_fp32, yp_fp32, fp32_acc = eval_onnx(sess_fp32_auto, fp32_batch, "ONNX FP32")
    yt_int8, yp_int8, int8_acc = eval_onnx(sess_int8_auto, int8_batch, "ONNX INT8")
    agreement_fp32_int8 = float(np.mean(yp_fp32 == yp_int8))

    results = {
        "system_info": sys_info,
        "size_audit": size_audit,
        "latency_benchmark": latency_bench,
        "per_stage_latency": per_stage,
        "val_accuracy_comparison": {
            "n_val_samples": int(len(val_idx)),
            "onnx_fp32": fp32_acc,
            "onnx_int8": int8_acc,
            "fp32_vs_int8_prediction_agreement_pct": round(agreement_fp32_int8 * 100.0, 3),
            "acc_delta_int8_minus_fp32_pct": round((int8_acc["overall_acc_301"] - fp32_acc["overall_acc_301"]) * 100.0, 4),
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }

    with open("audit_icmai/task3_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved audit_icmai/task3_results.json in {results['elapsed_sec']}s")


if __name__ == "__main__":
    main()
