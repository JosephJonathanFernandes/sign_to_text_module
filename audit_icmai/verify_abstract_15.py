"""
Verify the 15 ICMAI-MAC Abstract (ID 116) claims:
- Learned attention.sigma and temperatures in models/model.pth
- Recompute Macro F1 and Overall Accuracy on BOTH:
    (a) Held-out val split (28,139 samples) and val subset of evaluate_robustness (27,754 samples)
    (b) Original evaluate_robustness.py evaluation set (92,519 samples)
- Exact tensor shapes through every layer of SignLanguageGRU on (1, 20, 506)
Saves audit_icmai/abstract_15_verification.json
"""
import os, sys, json, time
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

    ckpt = torch.load("models/model.pth", map_location="cpu", weights_only=False)
    sd = ckpt["model_state_dict"]
    model = SignLanguageGRU(num_classes=ckpt["num_classes"]).eval()
    model.load_state_dict(sd, strict=True)

    # 1. Inspect learned attention parameters in models/model.pth
    learned_attn = {
        "sigma_init_cfg": cfg.model.proximity_sigma,
        "learnable_sigma_cfg": cfg.model.learnable_proximity_sigma,
        "learned_sigma_in_ckpt": float(sd["attention.sigma"].item()),
        "learned_head_temperatures": [float(sd[f"attention.temperatures.{k}"].item()) for k in range(4)],
        "learned_spatial_temperature": float(sd["spatial_attention.temperature"].item()),
    }
    print("Learned attention params:", json.dumps(learned_attn, indent=2), flush=True)

    # 2. Trace exact tensor shapes through SignLanguageGRU via forward hooks
    shapes_trace = []
    hooks = []
    def register(name, mod):
        def _hk(m, inp, out):
            in_s = [list(t.shape) for t in inp if isinstance(t, torch.Tensor)]
            if isinstance(out, torch.Tensor):
                out_s = list(out.shape)
            elif isinstance(out, tuple):
                out_s = [list(t.shape) if isinstance(t, torch.Tensor) else type(t).__name__ for t in out]
            else:
                out_s = str(type(out))
            shapes_trace.append({"stage": name, "in": in_s, "out": out_s})
        hooks.append(mod.register_forward_hook(_hk))

    register("spatial_gnn", model.spatial_gnn)
    register("conv_pw", model.conv_pw)
    register("conv_dw", model.conv_dw)
    register("conv_pw2", model.conv_pw2)
    register("conv_norm_groupnorm", model.conv_norm)
    register("frame_weight_scorer", model.frame_weight_scorer)
    register("input_proj", model.input_proj)
    register("bigru_3layer", model.gru)
    register("post_gru_layernorm", model.layer_norm)
    register("hybrid_attention", model.attention)
    register("spatial_attention_noop", model.spatial_attention)
    register("fc_classifier", model.fc)

    with torch.no_grad():
        x_dummy = torch.randn(1, 20, 506)
        p_dummy = torch.rand(1, 20)
        _ = model(x_dummy, proximity=p_dummy)
    for h in hooks:
        h.remove()
    print("Tensor shape trace:", json.dumps(shapes_trace, indent=2), flush=True)

    # 3. Recompute metrics on BOTH 28,139 (held-out val) and 92,519 (original evaluate_robustness set)
    neg_root = os.path.join(os.path.dirname(cfg.paths.processed_dir), "processed_negatives")
    ds = ISLDataset(augment=False, oversample=False, neg_root=neg_root)
    labels = np.array([_sample_label(s) for s in ds.samples], dtype=np.int64)
    reject_idx = ds.class_to_idx.get("__reject__", -1)
    idx_to_domain = {v: k for k, v in ds.domain_to_idx.items()}
    train_idx, val_idx = _disjoint_stratified_split(ds.samples, labels, cfg.training.val_split, cfg.training.random_seed)
    val_set = set(val_idx.tolist())

    # Original evaluate_robustness.py index list (92,519 samples)
    rob_indices = []
    for i, s in enumerate(ds.samples):
        cls_i = s[1]
        d_str = idx_to_domain.get(s[3], "unknown")
        if cls_i == reject_idx or d_str in ("webcam", "MVI"):
            rob_indices.append(i)
    rob_set = set(rob_indices)

    # Evaluate ALL 93,798 samples ONCE in batch=128 (~80-100s on 11 threads!) so we can slice ANY subset exact!
    print(f"Evaluating all {len(ds)} dataset samples in batches of 128...", flush=True)
    loader = DataLoader(ds, batch_size=128, shuffle=False, num_workers=0)
    all_preds = []
    ts = time.time()
    with torch.no_grad():
        for b_i, (seqs, prox, _, _, _) in enumerate(loader):
            out = model(seqs, proximity=prox)["sign_logits"]
            all_preds.append(out.argmax(dim=1).numpy())
            if (b_i + 1) % 200 == 0:
                print(f"  Batch {b_i+1}/{len(loader)} ({time.time()-ts:.1f}s)...", flush=True)
    y_pred_all = np.concatenate(all_preds)
    y_true_all = labels
    print(f"Full dataset pass done in {time.time()-ts:.1f}s!", flush=True)

    def eval_subset(idx_arr, name):
        yt = y_true_all[idx_arr]
        yp = y_pred_all[idx_arr]
        acc = float(accuracy_score(yt, yp))
        mp, mr, mf1, _ = precision_recall_fscore_support(yt, yp, labels=np.arange(len(ds.classes)), average="macro", zero_division=0)
        wf1 = float(precision_recall_fscore_support(yt, yp, labels=np.arange(len(ds.classes)), average="weighted", zero_division=0)[2])
        sm = (yt != reject_idx)
        acc_300 = float(accuracy_score(yt[sm], yp[sm]))
        mp300, mr300, mf1_300, _ = precision_recall_fscore_support(yt[sm], yp[sm], labels=np.arange(300), average="macro", zero_division=0)
        res = {
            "subset_name": name,
            "n_samples": int(len(idx_arr)),
            "overall_acc_301_pct": round(acc * 100.0, 2),
            "overall_acc_301_raw": acc,
            "macro_precision_301_pct": round(float(mp) * 100.0, 2),
            "macro_recall_301_pct": round(float(mr) * 100.0, 2),
            "macro_f1_301_pct": round(float(mf1) * 100.0, 2),
            "weighted_f1_301_pct": round(wf1 * 100.0, 2),
            "signs_only_acc_300_pct": round(acc_300 * 100.0, 2),
            "signs_only_macro_f1_300_pct": round(float(mf1_300) * 100.0, 2),
        }
        print(f"[{name}] n={res['n_samples']} | Acc301={res['overall_acc_301_pct']}% | MacroP/R/F1={res['macro_precision_301_pct']}/{res['macro_recall_301_pct']}/{res['macro_f1_301_pct']}% | Acc300={res['signs_only_acc_300_pct']}%", flush=True)
        return res

    rob_val_only = np.array([i for i in rob_indices if i in val_set], dtype=np.int64)
    metrics_comparison = {
        "original_evaluate_robustness_92519": eval_subset(np.array(rob_indices, dtype=np.int64), "Original evaluate_robustness.py set (92,519)"),
        "held_out_val_all_28139": eval_subset(val_idx, "Full Held-Out Val Split (28,139)"),
        "held_out_val_rob_subset_27754": eval_subset(rob_val_only, "Held-Out Val (webcam+MVI+reject, 27,754)"),
        "train_split_65659": eval_subset(train_idx, "Training Split Only (65,659)"),
    }

    out = {
        "learned_attention": learned_attn,
        "tensor_shape_trace": shapes_trace,
        "metrics_comparison": metrics_comparison,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    with open("audit_icmai/abstract_15_verification.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Saved audit_icmai/abstract_15_verification.json in {out['elapsed_sec']}s", flush=True)

if __name__ == "__main__":
    main()
