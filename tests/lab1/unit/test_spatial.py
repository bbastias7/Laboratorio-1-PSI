import numpy as np
import pytest

from psi_lab.lab1.filtros import respuesta_frecuencia
from psi_lab.lab1.spatial import antialias_kernel, downsample, separable_fir, zone_plate


@pytest.mark.parametrize("factor", [2, 4])
def test_antialias_kernel_meets_the_passband_and_stopband_targets(factor):
    kernel = antialias_kernel(factor)
    frequencies, response = respuesta_frecuencia(kernel, 1.0, n=8193)
    gain = np.abs(response)
    np.testing.assert_allclose(gain[frequencies <= 0.3 / factor], 1.0, atol=0.005)
    assert gain[frequencies >= 0.5 / factor].max() < 10 ** (-50 / 20)


@pytest.mark.parametrize("size", [16, 17])
def test_zone_plate_matches_the_analytic_profile(size):
    plate = zone_plate(size)
    center = size // 2
    assert plate.shape == (size, size)
    assert plate.min() >= 0 and plate.max() <= 1
    assert plate[center, center] == pytest.approx(1)
    assert plate[center + 1, center + 2] == pytest.approx((1 + np.cos(5 * np.pi / size)) / 2)


@pytest.mark.parametrize("factor", [2, 4])
def test_downsampling_preserves_the_selected_pixel_coordinates(factor):
    image = np.arange(7 * 9).reshape(7, 9)
    expected = [[image[y, x] for x in range(0, 9, factor)] for y in range(0, 7, factor)]
    np.testing.assert_array_equal(downsample(image, factor), expected)


def test_identity_kernel_preserves_even_the_border():
    image = np.arange(35).reshape(5, 7)
    np.testing.assert_array_equal(separable_fir(image, [0, 1, 0]), image)


def test_unit_gain_preserves_a_constant():
    image = np.full((8, 9), 0.5)
    np.testing.assert_allclose(separable_fir(image, [0.25, 0.5, 0.25]), image)


def test_two_passes_give_the_outer_product_impulse_response():
    impulse = np.zeros((7, 9))
    impulse[3, 4] = 1
    # Un núcleo asimétrico distingue la convolución de la correlación.
    kernel = [0.1, 0.3, 0.6]
    expected = np.zeros_like(impulse)
    expected[2:5, 3:6] = np.outer(kernel, kernel)
    np.testing.assert_allclose(separable_fir(impulse, kernel), expected)
