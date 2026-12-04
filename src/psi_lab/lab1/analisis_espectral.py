"""Análisis espectral de imágenes: magnitud, fase e intercambio de fase."""

import numpy as np

from psi_lab.lab1.dft import dft2d, idft2d


def _directa(imagen, propia):
    """DFT 2D con frecuencia cero en [0, 0]
    propia = True usa dft2d (lenta)"""
    return dft2d(imagen) if propia else np.fft.fft2(imagen)


def _inversa(F, propia):
    """IDFT 2D, devuelve la parte real (imagenes reales)"""
    return idft2d(F).real if propia else np.fft.ifft2(F).real


def espectro_2d(imagen, propia=False):
    """DFT 2D centrada: la frecuencia cero queda en el centro de la matriz
    Parámetros
        imagen, matriz 2D real (escala de grises)
        propia, si es True usa dft2d del integrante 1 en dft.py si no, np.fft.fft2

    Retorna una matriz del mismo tamaño que imagen
    """
    imagen = np.asarray(imagen, dtype=float)
    return np.fft.fftshift(_directa(imagen, propia))


def magnitud_log(F):
    """Magnitud en escala logaritmica, log(1 + |F|)"""
    return np.log1p(np.abs(F))


def fase(F):
    """Fase en radianes, en el intervalo (-pi, pi"""
    return np.angle(F)


def intercambiar_fase(img_a, img_b, propia=False):
    """Retorna (|A| con fase de B, |B| con fase de A)

    Las dos imagenes deben tener el mismo tamano
    """
    img_a = np.asarray(img_a, dtype=float)
    img_b = np.asarray(img_b, dtype=float)
    if img_a.shape != img_b.shape:
        raise ValueError("Las imágenes deben tener el mismo tamaño")

    FA = _directa(img_a, propia)
    FB = _directa(img_b, propia)
    mezcla_ab = _inversa(np.abs(FA) * np.exp(1j * np.angle(FB)), propia)
    mezcla_ba = _inversa(np.abs(FB) * np.exp(1j * np.angle(FA)), propia)
    return mezcla_ab, mezcla_ba