"""Full-reference quality metrics for grayscale images."""

import numpy as np
from skimage.metrics import structural_similarity


def _image_pair(reference, image, data_range):
    if not np.isfinite(data_range) or data_range <= 0:
        raise ValueError("data_range must be positive and finite")
    # La resta en enteros sin signo puede desbordar antes de elevar al cuadrado.
    reference = np.asarray(reference, dtype=np.float64)
    image = np.asarray(image, dtype=np.float64)
    if reference.ndim != 2 or reference.size == 0 or reference.shape != image.shape:
        raise ValueError("expected two nonempty grayscale images of the same shape")
    if not np.isfinite(reference).all() or not np.isfinite(image).all():
        raise ValueError("images must contain only finite values")
    return reference, image


def psnr(reference, image, data_range=1.0):
    """Return peak signal-to-noise ratio in dB, or infinity for an exact match."""
    reference, image = _image_pair(reference, image, data_range)
    mean_squared_error = np.mean((reference - image) ** 2)
    if mean_squared_error == 0:
        return float("inf")
    return float(20 * np.log10(data_range) - 10 * np.log10(mean_squared_error))


def ssim(reference, image, data_range=1.0):
    """Return mean structural similarity using a 7-by-7 window."""
    reference, image = _image_pair(reference, image, data_range)
    if min(image.shape) < 7:
        raise ValueError("SSIM requires at least 7 pixels along each axis")
    # Ambas imágenes comparten el rango nominal, incluso si una perdió contraste.
    return float(structural_similarity(reference, image, data_range=data_range, win_size=7))
