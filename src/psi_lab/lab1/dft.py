"""Transformada discreta de Fourier y su inversa por definición."""

import numpy as np


def _validar_vector(valores, nombre):
    valores = np.asarray(valores)
    if valores.ndim != 1 or valores.size == 0:
        raise ValueError(f"{nombre} debe ser un vector unidimensional no vacío")
    if valores.dtype.kind not in "biufc":
        raise TypeError(f"{nombre} debe contener valores numéricos reales o complejos")
    if not np.isfinite(valores).all():
        raise ValueError(f"{nombre} debe contener solo valores finitos")
    return valores


def dft(x):
    """Calcula la DFT mediante la suma de x[n] * exp(-2j * pi * k * n / N).

    Parámetros:
        x: Vector no vacío de N muestras reales o complejas finitas.

    Retorna:
        Arreglo complejo de N coeficientes, en orden k = 0, ..., N - 1.
    """
    x = _validar_vector(x, "x")
    cantidad = x.size
    n = np.arange(cantidad)
    X = np.empty(cantidad, dtype=np.complex128)

    for k in range(cantidad):
        X[k] = np.sum(x * np.exp(-2j * np.pi * k * n / cantidad))

    return X


def idft(X):
    """Calcula la DFT inversa con exponente positivo y normalización 1 / N.

    Parámetros:
        X: Vector no vacío de N coeficientes reales o complejos finitos.

    Retorna:
        Arreglo complejo de N muestras, en orden n = 0, ..., N - 1.
    """
    X = _validar_vector(X, "X")
    cantidad = X.size
    k = np.arange(cantidad)
    x = np.empty(cantidad, dtype=np.complex128)

    for n in range(cantidad):
        x[n] = np.sum(X * np.exp(2j * np.pi * k * n / cantidad)) / cantidad

    return x
