"""Input schema and preprocessing - shared by the service, the tests and the load test.

Input schema : one 28 x 28 grayscale image, float32 pixel values in [0, 1] (raw pixel / 255), row-major.
Model input  : the same image normalised exactly as in training, (x - 0.2860) / 0.3530, shape 1 x 1 x 28 x 28.
Output schema: 10 class probabilities (softmax of the logits) that sum to 1.
"""

from __future__ import annotations

import hashlib

import numpy as np

HEIGHT = WIDTH = 28
MEAN, STD = 0.2860, 0.3530
CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]


class InputError(ValueError):
    """Raised for an input that does not match the schema; the API turns it into HTTP 400."""


def validate_image(image) -> np.ndarray:
    """Check shape (28 x 28), numeric finite values and range [0, 1]; return a float32 array."""
    try:
        arr = np.asarray(image, dtype=np.float32)
    except (ValueError, TypeError) as e:
        raise InputError(f"image must be a 28x28 array of numbers: {e}") from None
    if arr.shape != (HEIGHT, WIDTH):
        raise InputError(f"image must have shape [28, 28], got {list(arr.shape)}")
    if not np.all(np.isfinite(arr)):
        raise InputError("image contains NaN or infinite values")
    lo, hi = float(arr.min()), float(arr.max())
    if lo < 0.0 or hi > 1.0:
        raise InputError(f"pixel values must be in [0, 1] (raw pixel / 255), got min {lo:.4g}, max {hi:.4g}")
    return arr


def normalise(arr: np.ndarray) -> np.ndarray:
    """28 x 28 in [0, 1] -> 1 x 1 x 28 x 28 float32, normalised like the training data."""
    return ((arr - MEAN) / STD).astype(np.float32).reshape(1, 1, HEIGHT, WIDTH)


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def input_hash(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr, dtype=np.float32).tobytes()).hexdigest()[:16]
