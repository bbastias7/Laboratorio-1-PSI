"""Flujo completo del caso aplicado con señales sintéticas, sin descargas."""

import numpy as np
import pytest

from psi_lab.lab1.caso_imagen import (
    detectar_picos, filtro_notch, interferencia_periodica, pasabajos_gaussiano,
    posiciones_pico, psnr, ssim)

N = 128
COMPONENTES = [(0.15, 19 / N, 13 / N), (0.10, -30 / N, 22 / N)]


def _imagen_sintetica():
    """Gradiente suave con disco y rectángulo, valores en [0, 1]."""
    y, x = np.mgrid[0:N, 0:N]
    imagen = 0.3 + 0.3 * x / N + 0.2 * y / N
    imagen += 0.25 * (((y - 50) ** 2 + (x - 45) ** 2) < 18 ** 2)
    imagen[85:110, 70:105] += 0.2
    return np.clip(imagen, 0, 1)


@pytest.fixture(scope="module")
def flujo():
    limpia = _imagen_sintetica()
    ruidosa, _ = interferencia_periodica(limpia, COMPONENTES)
    return limpia, ruidosa


def test_los_picos_detectados_son_los_de_la_interferencia(flujo):
    _, ruidosa = flujo
    esperadas = set()
    for _, u0, v0 in COMPONENTES:
        esperadas |= set(posiciones_pico((N, N), u0, v0))
    picos = detectar_picos(ruidosa)
    assert len(picos) == len(COMPONENTES)
    assert all(p in esperadas for p in picos)


@pytest.mark.parametrize("tipo, radio", [("ideal", 3), ("gaussiano", 2)])
def test_notch_supera_el_umbral_y_al_pasabajos(flujo, tipo, radio):
    limpia, ruidosa = flujo
    filtrada, picos, _ = filtro_notch(ruidosa, radio, tipo)
    assert len(picos) == len(COMPONENTES)

    psnr_entrada = psnr(limpia, ruidosa)
    psnr_notch = psnr(limpia, filtrada)
    psnr_pasabajos = psnr(limpia, pasabajos_gaussiano(ruidosa, 2))
    assert psnr_notch > 40
    assert psnr_notch > psnr_entrada + 20
    assert psnr_notch > psnr_pasabajos
    assert ssim(limpia, filtrada) > ssim(limpia, ruidosa)
