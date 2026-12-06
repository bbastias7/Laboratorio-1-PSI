import numpy as np
import pytest

from psi_lab.lab1.dft import espectro
from psi_lab.lab1.muestreo import frecuencia_alias, muestrear


def test_cantidad_y_separacion_de_muestras():
    fs = 10
    t, x = muestrear(np.sin, fs, 1.2)

    assert t.shape == x.shape == (12,)
    assert t[0] == 0
    np.testing.assert_allclose(np.diff(t), 1 / fs)


def test_muestrear_funcion_lineal():
    t, x = muestrear(lambda t: 2 * t + 1, 4, 1)

    np.testing.assert_allclose(t, [0, 0.25, 0.5, 0.75])
    np.testing.assert_allclose(x, [1, 1.5, 2, 2.5])


def test_muestrear_senal_constante_con_duracion_fraccionaria():
    t, x = muestrear(lambda t: 2, 10, 0.34)

    np.testing.assert_allclose(t, [0, 0.1, 0.2])
    np.testing.assert_array_equal(x, [2, 2, 2])


@pytest.mark.parametrize("f", [3, 7, 13, 23])
def test_frecuencia_alias_de_tres_hz(f):
    assert frecuencia_alias(f, 10) == 3


def test_cosenos_de_tres_y_siete_hz_producen_las_mismas_muestras():
    _, x_3 = muestrear(lambda t: np.cos(2 * np.pi * 3 * t), 10, 1)
    _, x_7 = muestrear(lambda t: np.cos(2 * np.pi * 7 * t), 10, 1)

    np.testing.assert_allclose(x_3, x_7, rtol=0, atol=1e-12)


@pytest.mark.parametrize(("f", "esperada"), [(0, 0), (10, 0), (5, 5), (15, 5)])
def test_frecuencia_alias_en_cero_y_nyquist(f, esperada):
    assert frecuencia_alias(f, 10) == esperada


@pytest.mark.parametrize(("fs", "duracion"), [(0, 1), (10, -1), (10, np.inf)])
def test_muestrear_rechaza_parametros_invalidos(fs, duracion):
    with pytest.raises(ValueError):
        muestrear(np.sin, fs, duracion)


@pytest.mark.parametrize(("f", "fs"), [(3, 0), (3, np.inf), (np.nan, 10)])
def test_frecuencia_alias_rechaza_parametros_invalidos(f, fs):
    with pytest.raises(ValueError):
        frecuencia_alias(f, fs)


@pytest.mark.parametrize(
    ("minimo", "maximo", "signo"),
    [
        pytest.param(0, 1, 1, id="debajo-de-nyquist"),
        pytest.param(1, 2, -1, id="entre-nyquist-y-fs"),
        pytest.param(3, 12, 1, id="varios-multiplos-por-arriba"),
        pytest.param(3, 12, -1, id="varios-multiplos-por-debajo"),
    ],
)
def test_pico_espectral_coincide_con_alias_para_frecuencias_aleatorias(minimo, maximo, signo):
    rng = np.random.default_rng(13318)
    for _ in range(12):
        fs = rng.uniform(20, 200)
        cantidad = rng.integers(16, 65)
        k = rng.integers(1, (cantidad + 1) // 2)
        vueltas = rng.integers(minimo, maximo)
        # El tono completa vueltas*N ± k ciclos en N muestras. Su alias
        # cae en un bin interior y el pico se puede medir sin fuga de rejilla.
        f = (vueltas + signo * k / cantidad) * fs
        _, x = muestrear(lambda t: np.cos(2 * np.pi * f * t), fs, cantidad / fs)

        freqs, amp = espectro(x, fs, ventana="rect")

        # 1e-12 Hz cubre el redondeo del módulo y de la rejilla. El menor
        # paso entre bins de estos casos es 20/64 Hz.
        np.testing.assert_allclose(
            freqs[np.argmax(amp)], frecuencia_alias(f, fs), rtol=0, atol=1e-12
        )


@pytest.mark.parametrize("multiplo", [0, 0.5, 7, 7.5])
def test_pico_espectral_coincide_con_alias_en_dc_y_nyquist(multiplo):
    fs = 64
    f = multiplo * fs
    # El coseno de fase cero da muestras constantes o alternantes no nulas.
    _, x = muestrear(lambda t: np.cos(2 * np.pi * f * t), fs, 0.5)

    freqs, amp = espectro(x, fs, ventana="rect")

    pico = np.argmax(amp)
    assert freqs[pico] == frecuencia_alias(f, fs)
    assert amp[pico] == pytest.approx(1, rel=1e-12, abs=1e-12)
