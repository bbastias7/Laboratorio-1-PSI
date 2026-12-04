"""Interferencia periodica sintetica y localizacion de sus picos."""

import numpy as np


def interferencia_periodica(imagen, componentes):
    """Suma cosenos 2D a una imagen

    Parametros:
        imagen: matriz 2D
        componentes: lista de (A, u0, v0) con u0, v0 en ciclos/pixel.
            Si u0 = ku / columnas y v0 = kv / filas (ku, kv enteros), los
            picos caen exactamente en un bin (sin fuga espectral).

    Retorna (imagen_con_ruido, ruido), ambas del tamaño de imagen
    """
    imagen = np.asarray(imagen, dtype=float)
    filas, columnas = imagen.shape
    y, x = np.mgrid[0:filas, 0:columnas]
    ruido = np.zeros_like(imagen)
    for A, u0, v0 in componentes:
        ruido += A * np.cos(2 * np.pi * (u0 * x + v0 * y))
    return imagen + ruido, ruido


def posiciones_pico(forma, u0, v0):
    """indices (fila, columna) de los dos picos en el espectro centrado.

    Para u0 = ku/columnas y v0 = kv/filas, los picos estan en
    (cy + kv, cx + ku) y (cy - kv, cx - ku), con cy = filas // 2 y
    cx = columnas // 2 (convención de np.fft.fftshift).
    """
    filas, columnas = forma
    cy, cx = filas // 2, columnas // 2
    kv = int(round(v0 * filas))
    ku = int(round(u0 * columnas))
    return (cy + kv, cx + ku), (cy - kv, cx - ku)