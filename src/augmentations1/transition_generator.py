import random
import numpy as np

def create_transition_sample(signA, signB):
    """
    Generate synthetic transition examples for reject class.
    Build transition sample using: last 10 frames of signA + first 10 frames of signB.
    Also adds an interpolation/crossfade over 5 frames in the middle.

    Args:
        signA: np.ndarray (20, feature_dim)
        signB: np.ndarray (20, feature_dim)

    Returns:
        np.ndarray: synthetic transition sequence of shape (20, feature_dim)
    """
    # Ensure sequences have at least 10 frames
    if signA.shape[0] < 10 or signB.shape[0] < 10:
        # Fallback to simple concatenation if sequences are too short
        min_len = min(signA.shape[0], signB.shape[0]) // 2
        partA = signA[-min_len:]
        partB = signB[:min_len]
        return np.concatenate([partA, partB], axis=0)

    partA = signA[-10:].copy()
    partB = signB[:10].copy()
    
    transition = np.concatenate([partA, partB], axis=0)
    
    # Optional interpolation/crossfade over 5 frames at the boundary
    # The boundary is at index 10 (frames 9 and 10)
    # We will blend frames 8, 9, 10, 11, 12 using a linear alpha
    alpha = np.linspace(0, 1, 5).reshape(-1, 1)
    
    # Take 5 frames from A and 5 frames from B for the blending region
    fade_A = signA[-5:]
    fade_B = signB[:5]
    
    blended = (1 - alpha) * fade_A + alpha * fade_B
    transition[8:13] = blended
    
    return transition

def generate_transition_dataset(dataset, allowed_indices=None, samples_per_class=None):
    """
    Randomly select pairs from different classes, generate multiple transition samples,
    and assign them to the 'reject' class.

    Args:
        dataset: The ISLDataset containing training samples
        allowed_indices: Optional iterable of dataset indices to restrict donor sampling
                         (prevents train/val donor leakage).
        samples_per_class: Optional override for TRANSITION_SAMPLES_PER_CLASS.

    Returns:
        List of tuples: [(transition_sequence, reject_label_index), ...] (shuffled)
    """
    from src.config.continuous_signing import TRANSITION_SAMPLES_PER_CLASS

    per_class_target = TRANSITION_SAMPLES_PER_CLASS if samples_per_class is None else int(samples_per_class)
    num_classes = dataset.num_classes
    reject_idx = dataset.class_to_idx.get("__reject__", num_classes)
    transitions = []

    use_hdf5 = getattr(dataset, 'use_hdf5', False)
    num_hdf5 = getattr(dataset, 'num_hdf5_samples', 0) if use_hdf5 else 0
    allowed_set = set(int(i) for i in allowed_indices) if allowed_indices is not None else None

    if use_hdf5:
        dataset._ensure_open()

    class_indices = {}
    for idx, sample in enumerate(dataset.samples):
        if allowed_set is not None and idx not in allowed_set:
            continue
        lbl = int(sample[1])
        if lbl == reject_idx:
            continue
        class_indices.setdefault(lbl, []).append(idx)

    def _load_seq(idx: int) -> np.ndarray:
        if use_hdf5 and idx < num_hdf5:
            return dataset.h5["features"][idx].copy().astype(np.float32)
        fpath = dataset.samples[idx][0]
        return np.load(fpath).astype(np.float32)

    all_classes = list(class_indices.keys())
    for cls in all_classes:
        other_classes = [c for c in all_classes if c != cls]
        if not other_classes:
            continue

        for _ in range(per_class_target):
            idxA = random.choice(class_indices[cls])
            other_cls = random.choice(other_classes)
            idxB = random.choice(class_indices[other_cls])

            try:
                signA = _load_seq(idxA)
                signB = _load_seq(idxB)
                trans_seq = create_transition_sample(signA, signB)
                transitions.append((trans_seq, reject_idx))
            except Exception:
                pass

    random.shuffle(transitions)
    return transitions
