"""Detección automatica de picos espectrales y filtros notch 2D

Usa np.fft y scipy.ndimage (maximum_filter, median_filter) como operaciones
auxiliares
"""

import numpy as np
from scipy.ndimage import maximum_filter, median_filter


def detectar_picos(imagen, umbral=1.5, radio_dc=8, vecindad=7,
                   tam_fondo=21, n_max=None, ventana=True):
    """Detecta automaticamente los picos de interferencia periodica.

    Parametros
        imagen, matriz 2D real
        umbral, residuo mnimo (log natural) sobre el fondo local
        radio_dc, píxeles alrededor del centro que se ignoran
        vecindad, tamaño de la ventana del maximo local (impar)
        tam_fondo, tamaño del filtro de mediana que estima el fondo
        n_max, maximo de picos a retornar (None = todos)
        ventana: aplica Hann y resta la media antes de la FFT (reduce lacruz de los ejes y la fuga de los bordes)

    Retorna lista de (fila, columna) en el espectro centrado, un representante
        por par simetrico (semiplano inferior), ordenados de mayor a menor
    """
    imagen = np.asarray(imagen, dtype=float)
    filas, cols = imagen.shape
    x = imagen - imagen.mean()
    if ventana:
        x = x * np.outer(np.hanning(filas), np.hanning(cols))
    logmag = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(x))))
    residuo = logmag - median_filter(logmag, size=tam_fondo, mode="nearest")

    cy, cx = filas // 2, cols // 2
    yy, xx = np.mgrid[0:filas, 0:cols]
    lejos = (yy - cy) ** 2 + (xx - cx) ** 2 > radio_dc ** 2
    es_max = residuo == maximum_filter(residuo, size=vecindad, mode="nearest")
    candidatos = es_max & lejos & (residuo > umbral)

    # un representante por par simétrico
    picos = [(int(r), int(c)) for r, c in np.argwhere(candidatos)
             if r > cy or (r == cy and c > cx)]
    picos.sort(key=lambda p: -residuo[p])
    return picos if n_max is None else picos[:n_max]


def _con_simetricos(forma, picos):
    """Cada pico (r, c) mas su simetrico respecto al centro del espectro"""
    cy, cx = forma[0] // 2, forma[1] // 2
    centros = []
    for r, c in picos:
        centros.append((r, c))
        centros.append((2 * cy - r, 2 * cx - c))
    return centros


def mascara_notch(forma, picos, radio, tipo="gaussiano"):
    """Mascara de rechazo H en el espectro centrado

    Parametros:
        forma, (filas, columnas)
        picos, lista de (fila, columna) en el espectro centrado
        radio, radio del notch en bins (ideal) o sigma (gaussiano)
        tipo, ideal o gaussiano

    Retorna matriz real de forma, simétrica, con valores en [0, 1]
    """
    if radio <= 0:
        raise ValueError("radio debe ser positivo")
    filas, cols = forma
    yy, xx = np.mgrid[0:filas, 0:cols]
    H = np.ones(forma)
    for r, c in _con_simetricos(forma, picos):
        d2 = (yy - r) ** 2 + (xx - c) ** 2
        if tipo == "ideal":
            H[d2 <= radio ** 2] = 0.0
        elif tipo == "gaussiano":
            H *= 1.0 - np.exp(-d2 / (2.0 * radio ** 2))
        else:
            raise ValueError("tipo debe ser 'ideal' o 'gaussiano'")
    return H


def aplicar_mascara(imagen, H):
    """Filtra la imagen multiplicando su espectro centrado por H"""
    F = np.fft.fftshift(np.fft.fft2(np.asarray(imagen, dtype=float)))
    return np.fft.ifft2(np.fft.ifftshift(F * H)).real


def filtro_notch(imagen, radio=3, tipo="gaussiano", **kwargs):
    """Detecta los picos y aplica el notch. Retorna (filtrada, picos, H).

    **kwargs se pasan a detectar_picos (umbral, radio_dc, ...).
    """
    picos = detectar_picos(imagen, **kwargs)
    H = mascara_notch(np.shape(imagen), picos, radio, tipo)
    return aplicar_mascara(imagen, H), picos, H