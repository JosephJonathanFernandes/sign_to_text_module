# Test Fixtures

- `real_sign_samples.npz`: A **regression fixture of 5 samples** (`['4', 'sign', 'y', 'beautiful', 'z']`) taken from the held-out split (`seed=42`, `val_split=0.30`) with no SHA-256 duplicate in training. All 5 samples are from `domain: webcam` (the author's and family's own consented recordings) and contain 3D landmark coordinates only. It is a smoke/regression check that the API loads and predicts expected classes, **not** accuracy evidence.
