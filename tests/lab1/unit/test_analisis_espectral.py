import numpy as np
import pytest

from psi_lab.lab1.analisis_espectral import ( espectro_2d, fase, intercambiar_fase)


def _imagen(semilla, forma=(16, 16)):
    return np.random.default_rng(semilla).random(forma)


def test_dft_propia_coincide_con_numpy():
    img = _imagen(0)
    assert np.allclose(espectro_2d(img, propia=True), espectro_2d(img))


def test_reconstruccion_desde_magnitud_y_fase():
    img = _imagen(1)
    F = espectro_2d(img)
    F2 = np.abs(F) * np.exp(1j * fase(F))
    rec = np.fft.ifft2(np.fft.ifftshift(F2)).real
    assert np.allclose(rec, img)


def test_intercambio_con_la_misma_imagen_es_identidad():
    img = _imagen(2)
    a, b = intercambiar_fase(img, img)
    assert np.allclose(a, img) and np.allclose(b, img)


def test_intercambio_conserva_la_magnitud_de_origen():
    A, B = _imagen(3), _imagen(4)
    mezcla, _ = intercambiar_fase(A, B)
    assert np.allclose(np.abs(np.fft.fft2(mezcla)), np.abs(np.fft.fft2(A)))


def test_intercambio_propio_coincide_con_numpy():
    A, B = _imagen(5), _imagen(6)
    propio = intercambiar_fase(A, B, propia=True)
    numpy_ = intercambiar_fase(A, B)
    assert np.allclose(propio[0], numpy_[0]) and np.allclose(propio[1], numpy_[1])


def test_tamanos_distintos_lanzan_error():
    with pytest.raises(ValueError):
        intercambiar_fase(_imagen(7), _imagen(8, (8, 8)))