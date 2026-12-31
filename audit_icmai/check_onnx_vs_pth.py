"""
Verify WHY model.onnx (87.77%) != model.pth (93.37%), and compute exact PyTorch per-domain accuracy on val_idx.
"""
import os, sys, json, time
from collections import defaultdict
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
import onnxruntime as ort

sys.path.insert(0, os.getcwd())
from src.core.config import get_config
from src.preprocessing.dataset import ISLDataset
from src.training.train import _disjoint_stratified_split, _sample_label
from src.training.model import SignLanguageGRU

cfg = get_config()
ckpt = torch.load("models/model.pth", map_location="cpu", weights_only=False)
sd = ckpt["model_state_dict"]

# Compare first weight in model_metadata.json vs model.pth
with open("models/model_metadata.json", "r", encoding="utf-8") as f:
    # Read only first 1200 chars to grab conv_pw.weight[0][0][0]
    head_txt = f.read(1200)
print("pth conv_pw.weight[0,:3,0]:", sd["conv_pw.weight"][0, :3, 0].tolist())
print("metadata head snippet:", head_txt[:500])

# Test single sample through PyTorch vs ONNX FP32
model = SignLanguageGRU(num_classes=ckpt["num_classes"]).eval()
model.load_state_dict(sd, strict=True)
sess = ort.InferenceSession("models/model.onnx", providers=["CPUExecutionProvider"])

neg_root = os.path.join(os.path.dirname(cfg.paths.processed_dir), "processed_negatives")
ds = ISLDataset(augment=False, oversample=False, neg_root=neg_root)
labels = np.array([_sample_label(s) for s in ds.samples], dtype=np.int64)
_, val_idx = _disjoint_stratified_split(ds.samples, labels, cfg.training.val_split, cfg.training.random_seed)
reject_idx = ds.class_to_idx.get("__reject__", -1)
idx_to_domain = {v: k for k, v in ds.domain_to_idx.items()}

seq0, prox0, lbl0, _, _ = ds[int(val_idx[0])]
with torch.no_grad():
    pt_out = model(seq0.unsqueeze(0), proximity=prox0.unsqueeze(0))["sign_logits"].numpy()[0]
ort_out = sess.run(None, {"input_seq": seq0.unsqueeze(0).numpy(), "proximity": prox0.unsqueeze(0).numpy()})[0][0]
print("Max logit diff on val[0]:", float(np.max(np.abs(pt_out - ort_out))))
print("PT argmax:", int(np.argmax(pt_out)), "ORT argmax:", int(np.argmax(ort_out)), "True:", int(lbl0))

# Also check if passing proximity=None vs proximity=prox0 changes anything, or batch=64 vs batch=1 in PyTorch!
seq_b4 = torch.stack([ds[int(val_idx[k])][0] for k in range(4)], dim=0)
prox_b4 = torch.stack([ds[int(val_idx[k])][1] for k in range(4)], dim=0)
with torch.no_grad():
    pt_b4_0 = model(seq_b4, proximity=prox_b4)["sign_logits"].numpy()[0]
print("Max logit diff PT batch=4 vs batch=1 on val[0]:", float(np.max(np.abs(pt_b4_0 - pt_out))))
