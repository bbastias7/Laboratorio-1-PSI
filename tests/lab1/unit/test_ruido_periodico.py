import numpy as np

from psi_lab.lab1.analisis_espectral import espectro_2d
from psi_lab.lab1.ruido_periodico import (
    interferencia_periodica,
    posiciones_pico,
)


def test_coseno_2d_produce_exactamente_dos_picos():
    n, A, ku, kv = 64, 0.5, 5, 3
    _, ruido = interferencia_periodica(np.zeros((n, n)), [(A, ku / n, kv / n)])
    mag = np.abs(espectro_2d(ruido))
    picos = np.argwhere(mag > 1e-9 * mag.max())
    esperados = set(posiciones_pico((n, n), ku / n, kv / n))
    assert {tuple(p) for p in picos} == esperados


def test_magnitud_del_pico_es_A_F_C_sobre_2():
    filas, cols, A = 48, 64, 0.3
    _, ruido = interferencia_periodica(
        np.zeros((filas, cols)), [(A, 7 / cols, 4 / filas)])
    mag = np.abs(espectro_2d(ruido))
    p, _ = posiciones_pico((filas, cols), 7 / cols, 4 / filas)
    assert np.isclose(mag[p], A * filas * cols / 2)


def test_imagen_no_cuadrada_posicion_fila_columna():
    filas, cols = 32, 64
    _, ruido = interferencia_periodica(
        np.zeros((filas, cols)), [(1.0, 10 / cols, 2 / filas)])
    mag = np.abs(espectro_2d(ruido))
    assert np.unravel_index(np.argmax(mag), mag.shape) in set(
        posiciones_pico((filas, cols), 10 / cols, 2 / filas))