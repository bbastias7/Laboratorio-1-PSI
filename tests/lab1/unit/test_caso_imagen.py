import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

import psi_lab.lab1.caso_imagen as caso
from psi_lab.lab1.caso_imagen import nucleo_gaussiano, pasabajos_gaussiano


@pytest.mark.parametrize("sigma", [0.5, 1.0, 2.0, 3.7])
def test_nucleo_suma_uno_y_es_simetrico(sigma):
    h = nucleo_gaussiano(sigma)
    assert h.sum() == pytest.approx(1.0, abs=1e-12)
    np.testing.assert_allclose(h, h[::-1], atol=1e-15)
    assert h.argmax() == h.size // 2


@pytest.mark.parametrize("sigma, truncar", [(2.0, 4.0), (1.3, 3.0), (3.0, 2.5)])
def test_nucleo_respeta_el_radio_de_truncamiento(sigma, truncar):
    h = nucleo_gaussiano(sigma, truncar)
    assert h.size == 2 * int(truncar * sigma + 0.5) + 1


@pytest.mark.parametrize("sigma", [0, -1.0, float("nan"), float("inf")])
def test_nucleo_rechaza_sigma_invalido(sigma):
    with pytest.raises(ValueError):
        nucleo_gaussiano(sigma)


@pytest.mark.parametrize("forma, sigma", [((64, 48), 1.0), ((64, 48), 2.0), ((20, 33), 6.0)])
def test_pasabajos_coincide_con_scipy_en_modo_wrap(forma, sigma):
    imagen = np.random.default_rng(1).random(forma)
    esperado = gaussian_filter(imagen, sigma, mode="wrap")
    np.testing.assert_allclose(pasabajos_gaussiano(imagen, sigma), esperado, atol=1e-10, rtol=0)


def test_pasabajos_conserva_forma_y_media():
    imagen = np.random.default_rng(2).random((40, 56))
    salida = pasabajos_gaussiano(imagen, 2.0)
    assert salida.shape == imagen.shape
    assert salida.mean() == pytest.approx(imagen.mean(), abs=1e-12)


def test_imagen_constante_permanece_constante():
    salida = pasabajos_gaussiano(np.full((32, 24), 0.37), 3.0)
    np.testing.assert_allclose(salida, 0.37, atol=1e-12)


def test_atenua_mucho_mas_la_frecuencia_alta_que_la_baja():
    n = 128
    x = np.arange(n)[None, :] * np.ones((n, 1))
    baja = np.cos(2 * np.pi * 2 * x / n)
    alta = np.cos(2 * np.pi * 40 * x / n)
    ganancia_baja = np.abs(pasabajos_gaussiano(baja, 2.0)).max()
    ganancia_alta = np.abs(pasabajos_gaussiano(alta, 2.0)).max()
    assert ganancia_baja > 0.9
    assert ganancia_alta < 1e-3


@pytest.mark.parametrize("imagen", [np.zeros(5), np.zeros((0, 4)), np.array([[np.nan, 1.0]])])
def test_pasabajos_valida_la_imagen(imagen):
    with pytest.raises(ValueError):
        pasabajos_gaussiano(imagen, 1.0)


def test_caso_imagen_expone_todo_lo_declarado_en_all():
    assert len(set(caso.__all__)) == len(caso.__all__)
    for nombre in caso.__all__:
        assert callable(getattr(caso, nombre)), nombre
