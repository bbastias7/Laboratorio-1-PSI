import numpy as np
import pytest

from psi_lab.lab1.metrics import psnr, ssim


def test_identical_images():
    image = np.arange(64, dtype=float).reshape(8, 8) / 63
    assert psnr(image, image) == float("inf")
    assert ssim(image, image) == pytest.approx(1)


def test_psnr_for_constant_error():
    reference = np.zeros((8, 8))
    assert psnr(reference, reference + 0.1) == pytest.approx(20)


def test_uint8_subtraction_uses_the_full_dynamic_range():
    black = np.zeros((8, 8), dtype=np.uint8)
    white = np.full_like(black, 255)
    assert psnr(black, white, data_range=255) == pytest.approx(0)
    assert ssim(black, white, data_range=255) == pytest.approx(0.0001 / 1.0001)


@pytest.mark.parametrize("metric", [psnr, ssim])
def test_shape_mismatch_is_rejected(metric):
    with pytest.raises(ValueError, match="same shape"):
        metric(np.zeros((8, 8)), np.zeros((8, 1)))


def test_ssim_needs_a_full_window():
    with pytest.raises(ValueError, match="7 pixels"):
        ssim(np.ones((6, 8)), np.ones((6, 8)))
