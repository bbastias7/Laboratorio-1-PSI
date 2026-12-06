import numpy as np
import pytest
from PIL import Image

from psi_lab.lab1.metrics import psnr, ssim
from psi_lab.lab1.sampling_experiment import save_sampling_figure
from psi_lab.lab1.spatial import downsample, downsample_antialiased, separable_fir, zone_plate


@pytest.mark.parametrize("factor", [2, 4])
def test_aliasing_of_a_nyquist_pattern(factor):
    # La decimación directa convierte las franjas alternas en un nivel constante falso.
    pattern = (np.indices((32, 32)).sum(axis=0) % 2).astype(float)
    direct = downsample(pattern, factor)
    filtered = downsample(separable_fir(pattern, [0.25, 0.5, 0.25]), factor)
    reference = np.full(direct.shape, 0.5)
    assert psnr(reference, direct) == pytest.approx(20 * np.log10(2))
    assert psnr(reference, filtered) == float("inf")
    assert ssim(reference, filtered) == pytest.approx(1)


def test_zone_plate_experiment_writes_a_png(tmp_path):
    output = tmp_path / "figures" / "plate.png"
    save_sampling_figure(zone_plate(64), "Zone plate", output)
    with Image.open(output) as figure:
        assert figure.format == "PNG"
        figure.verify()


@pytest.mark.parametrize("factor", [2, 4])
@pytest.mark.parametrize("stripe_axis", [0, 1])
def test_prefilter_preserves_low_tone_and_rejects_folded_tone(factor, stripe_axis):
    position = np.arange(129)
    low = np.cos(2 * np.pi * (0.125 / factor) * position)
    high = np.cos(2 * np.pi * (0.75 / factor) * position)
    # Los dos cosenos terminan en extremos: la reflexión prolonga el patrón sin saltos.
    clean = np.tile(0.5 + 0.2 * low, (17, 1))
    mixed = clean + 0.2 * high
    if stripe_axis == 0:
        clean, mixed = clean.T, mixed.T

    expected = downsample(clean, factor)
    direct = downsample(mixed, factor)
    filtered = downsample_antialiased(mixed, factor)
    assert np.max(np.abs(direct - expected)) == pytest.approx(0.2)
    np.testing.assert_allclose(filtered, expected, atol=0.002, rtol=0)
