---
description: Verify models/model.onnx and models/model_int8.onnx parity, dynamic batching, and EnsembleModel fidelity.
agent: ml-verifier
---

Verify the local ONNX artifacts against `models/model.pth` (optional extra paths or batch sizes in `$ARGUMENTS`):

1. Confirm `models/model.onnx` and `models/model_int8.onnx` exist and `models/model.onnx.data` does **not** exist.
2. Run dynamic batch checks (`B=1` and `B=4`) confirming output shape `(B, 301)` for both FP32 and INT8 and FP32 `max |logit diff| < 1e-4` vs `models/model.pth`.
3. Confirm `EnsembleModel` (`src/inference/onnx_ensemble.py`) produces probability drift `< 1e-5` vs direct `ONNXModelWrapper` output (verifying `np.log`, not `scipy.special.logit`).
4. Confirm `load_ensemble_with_onnx(max_models=1)` loads `models/model.onnx` (not from `models/backup/`) with `301` classes.
5. Report exact file sizes, max diffs, and PASS/FAIL per check.
