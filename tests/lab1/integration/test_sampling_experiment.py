import numpy as np
import pytest
from PIL import Image

from psi_lab.lab1.metrics import psnr, ssim
from psi_lab.lab1.sampling_experiment import save_sampling_figure
from psi_lab.lab1.spatial import downsample, separable_fir, zone_plate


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
