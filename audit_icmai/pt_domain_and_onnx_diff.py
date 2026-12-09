import os, sys, json
from collections import defaultdict
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, os.getcwd())
from src.core.config import get_config
from src.preprocessing.dataset import ISLDataset
from src.training.train import _disjoint_stratified_split, _sample_label
from src.training.model import SignLanguageGRU

cfg = get_config()
ckpt = torch.load("models/model.pth", map_location="cpu", weights_only=False)
sd = ckpt["model_state_dict"]

# Check if fc.3.weight in model_metadata.json matches model.pth!
with open("models/model_metadata.json", "r", encoding="utf-8") as f:
    meta = json.load(f)
meta_fc3 = np.array(meta["checkpoint"]["model_state_dict"]["fc.3.bias"])
pth_fc3 = sd["fc.3.bias"].numpy()
print("Max diff between model_metadata.json fc.3.bias and model.pth fc.3.bias:", float(np.max(np.abs(meta_fc3 - pth_fc3))))
print("meta epoch:", meta["checkpoint"].get("epoch"), "meta val_acc:", meta["checkpoint"].get("val_acc"))
print("pth  epoch:", ckpt.get("epoch"), "pth  val_acc:", ckpt.get("val_acc"))

model = SignLanguageGRU(num_classes=ckpt["num_classes"]).eval()
model.load_state_dict(sd, strict=True)

neg_root = os.path.join(os.path.dirname(cfg.paths.processed_dir), "processed_negatives")
ds = ISLDataset(augment=False, oversample=False, neg_root=neg_root)
labels = np.array([_sample_label(s) for s in ds.samples], dtype=np.int64)
_, val_idx = _disjoint_stratified_split(ds.samples, labels, cfg.training.val_split, cfg.training.random_seed)
reject_idx = ds.class_to_idx.get("__reject__", -1)
idx_to_domain = {v: k for k, v in ds.domain_to_idx.items()}

# Classify every val_idx by canonical domain
dom_map = {}
non_webcam_val = []
webcam_signs_total = 0
webcam_rej_total = 0
for orig_i in val_idx:
    orig_i = int(orig_i)
    s = ds.samples[orig_i]
    d_str = idx_to_domain.get(s[3], "unknown")
    if s[1] == reject_idx:
        fn = os.path.basename(s[0])
        if fn.startswith("webcam"): d_str = "webcam"
        elif fn.startswith("MVI"): d_str = "MVI"
        elif fn.startswith("cvae"): d_str = "cvae"
        else: d_str = "unknown"
    dom_map[orig_i] = d_str
    if d_str != "webcam":
        non_webcam_val.append(orig_i)
    else:
        if s[1] == reject_idx: webcam_rej_total += 1
        else: webcam_signs_total += 1

st = defaultdict(lambda: {"total": 0, "correct": 0, "signs_total": 0, "signs_correct": 0, "reject_total": 0, "reject_correct": 0})
loader = DataLoader(Subset(ds, non_webcam_val), batch_size=64, shuffle=False)
pos = 0
with torch.no_grad():
    for seqs, prox, lbls, _, _ in loader:
        preds = model(seqs, proximity=prox)["sign_logits"].argmax(dim=1).numpy()
        lbls_np = lbls.numpy()
        for k in range(len(preds)):
            oi = non_webcam_val[pos]
            pos += 1
            d_str = dom_map[oi]
            corr = int(preds[k] == lbls_np[k])
            st[d_str]["total"] += 1
            st[d_str]["correct"] += corr
            if lbls_np[k] == reject_idx:
                st[d_str]["reject_total"] += 1
                st[d_str]["reject_correct"] += corr
            else:
                st[d_str]["signs_total"] += 1
                st[d_str]["signs_correct"] += corr

# From task1_per_class.csv we have exact total correct signs and total correct rejects across ALL 28,139 val samples!
import csv
tot_signs_corr = 0
tot_rej_corr = 0
with open("audit_icmai/task1_per_class.csv", "r", encoding="utf-8") as cf:
    for r in csv.DictReader(cf):
        if int(r["class_idx"]) == reject_idx:
            tot_rej_corr += int(r["correct"])
        else:
            tot_signs_corr += int(r["correct"])

non_web_signs_corr = sum(v["signs_correct"] for v in st.values())
non_web_rej_corr = sum(v["reject_correct"] for v in st.values())
st["webcam"] = {
    "total": webcam_signs_total + webcam_rej_total,
    "correct": (tot_signs_corr - non_web_signs_corr) + (tot_rej_corr - non_web_rej_corr),
    "signs_total": webcam_signs_total,
    "signs_correct": tot_signs_corr - non_web_signs_corr,
    "reject_total": webcam_rej_total,
    "reject_correct": tot_rej_corr - non_web_rej_corr,
}

summary = {}
for d, v in sorted(st.items()):
    summary[d] = {
        **v,
        "overall_acc_pct": round(100.0 * v["correct"] / v["total"], 2) if v["total"] else 0.0,
        "signs_acc_pct": round(100.0 * v["signs_correct"] / v["signs_total"], 2) if v["signs_total"] else None,
        "reject_acc_pct": round(100.0 * v["reject_correct"] / v["reject_total"], 2) if v["reject_total"] else None,
    }
print("EXACT PyTorch per-domain val summary:", json.dumps(summary, indent=2))
with open("audit_icmai/pt_per_domain_val.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)
