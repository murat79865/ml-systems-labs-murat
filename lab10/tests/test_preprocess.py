"""Unit tests for input validation and preprocessing."""

import numpy as np
import pytest

from app.preprocess import InputError, input_hash, normalise, softmax, validate_image


def test_valid_image_passes_and_is_float32():
    arr = validate_image(np.full((28, 28), 0.5).tolist())
    assert arr.shape == (28, 28) and arr.dtype == np.float32


@pytest.mark.parametrize("shape", [(27, 28), (28, 27), (784,), (1, 28, 28), (28, 28, 3)])
def test_wrong_shape_rejected(shape):
    with pytest.raises(InputError, match="shape"):
        validate_image(np.zeros(shape).tolist())


@pytest.mark.parametrize("bad", [-0.01, 1.01, 255.0])
def test_out_of_range_rejected(bad):
    img = np.zeros((28, 28))
    img[3, 4] = bad
    with pytest.raises(InputError, match=r"\[0, 1\]"):
        validate_image(img.tolist())


def test_nan_rejected():
    img = np.zeros((28, 28))
    img[0, 0] = np.nan
    with pytest.raises(InputError, match="NaN"):
        validate_image(img.tolist())


def test_non_numeric_rejected():
    with pytest.raises(InputError):
        validate_image([["a"] * 28] * 28)


def test_ragged_rejected():
    with pytest.raises(InputError):
        validate_image([[0.0] * 28] * 27 + [[0.0] * 5])


def test_normalise_matches_training_transform():
    arr = np.zeros((28, 28), dtype=np.float32)
    arr[0, 0] = 1.0
    x = normalise(arr)
    assert x.shape == (1, 1, 28, 28) and x.dtype == np.float32
    assert x[0, 0, 0, 0] == pytest.approx((1.0 - 0.2860) / 0.3530, abs=1e-6)
    assert x[0, 0, 1, 1] == pytest.approx((0.0 - 0.2860) / 0.3530, abs=1e-6)


def test_softmax_is_a_distribution():
    p = softmax(np.array([1.0, 2.0, 3.0, -50.0]))
    assert p.sum() == pytest.approx(1.0) and np.all(p >= 0) and p.argmax() == 2


def test_hash_is_deterministic_and_sensitive():
    a = np.zeros((28, 28), dtype=np.float32)
    b = a.copy()
    b[5, 5] = 0.1
    assert input_hash(a) == input_hash(a.copy()) != input_hash(b)
