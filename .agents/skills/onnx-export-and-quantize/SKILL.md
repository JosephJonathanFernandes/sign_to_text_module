---
name: onnx-export-and-quantize
description: >-
  Export models/model.pth to self-contained opset-17 FP32 ONNX, apply dynamic INT8
  quantization, and verify PyTorch parity and dynamic batching (B=1, 4). Use when
  re-exporting checkpoints, updating src/inference/export_onnx.py or quantize_onnx.py,
  or debugging ONNX accuracy or shape regressions.
---

# ONNX Export, Dynamic INT8 Quantization & Parity Verification

## Steps

1. **Verify exporter settings** in `src/inference/export_onnx.py`:
   - Confirm `export_to_onnx()` uses `opset_version=17`, `dynamo=False`, and `dummy_batch=2` with dynamic axis `0: "batch"` on `input_seq`, `proximity`, and `logits`.
   - Note: `ExportConfig` and `parse_args()` default `--opset-version` to `18`, so always pass `--opset-version 17` explicitly on the CLI.

2. **Export FP32 ONNX from `models/model.pth`:**
   ```bash
   python src/inference/export_onnx.py --checkpoint models/model.pth --output models/model.onnx --opset-version 17
   ```
   - Confirm `models/model.onnx` is a single self-contained file (~`1.40 MiB`) and that **no** `models/model.onnx.data` sidecar was created.

3. **Run dynamic INT8 quantization:**
   ```bash
   python src/inference/quantize_onnx.py --model models/model.onnx --output models/model_int8.onnx
   ```
   - Confirm `models/model_int8.onnx` is ~`0.99 MiB` (`~29%` smaller than FP32 ONNX because `Conv1d` stays FP32 under dynamic quantization).

4. **Verify PyTorch parity and dynamic batching (`B=1` and `B=4`):**
   ```bash
   python -c "
   import numpy as np, torch, onnxruntime as ort
   from src.utils.quantization_utils import load_model_artifact
   pt, *_ = load_model_artifact('models/model.pth', map_location='cpu'); pt.eval()
   rng = np.random.default_rng(42)
   for b in (1, 4):
       x = rng.standard_normal((b, 20, 506)).astype(np.float32)
       p = x[:, :, 252].astype(np.float32)
       with torch.no_grad():
           ref = pt(torch.from_numpy(x), proximity=torch.from_numpy(p))['sign_logits'].numpy()
       for tag, path in [('FP32', 'models/model.onnx'), ('INT8', 'models/model_int8.onnx')]:
           out = ort.InferenceSession(path, providers=['CPUExecutionProvider']).run(None, {'input_seq': x, 'proximity': p})[0]
           assert out.shape == (b, 301), f'{tag} shape {out.shape}'
           if tag == 'FP32':
               diff = float(np.max(np.abs(ref - out)))
               assert diff < 1e-4, f'FP32 drift {diff}'
               print(f'B={b} FP32 max_diff={diff:.2e} OK')
           else:
               print(f'B={b} INT8 shape={out.shape} OK')
   "
   ```

5. **Verify wrapper probability fidelity and desktop discovery:**
   - Verify `EnsembleModel._infer_onnx` (`src/inference/onnx_ensemble.py`) uses `np.log(np.clip(probs, 1e-12, 1.0))` (never `scipy.special.logit`), and run:
     ```bash
     python -c "from src.inference.onnx_ensemble_integration import load_ensemble_with_onnx; m, c, n = load_ensemble_with_onnx(max_models=1); assert m[0].is_onnx and 'backup' not in str(m[0].model.onnx_path).lower() and n == 301; print(m[0].name, n)"
     ```
