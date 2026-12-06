import numpy as np

from psi_lab.lab1 import experimentos_dft


def test_benchmark_configurado_con_potencias_de_dos_entre_16_y_4096():
    assert experimentos_dft._TAMANOS_BENCHMARK == (16, 32, 64, 128, 256, 512, 1024, 2048, 4096)


def test_amplitud_db_utiliza_una_referencia_unica_y_un_piso_finito():
    amplitudes = np.array([2, 1, 0.1, 0.001, 1e-9, 0])

    niveles = experimentos_dft._amplitud_db(amplitudes)

    np.testing.assert_allclose(niveles, [6.02059991328, 0, -20, -60, -160, -160], atol=1e-10)
