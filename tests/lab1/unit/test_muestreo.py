import numpy as np
import pytest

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
