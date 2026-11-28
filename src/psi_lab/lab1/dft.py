"""Transformada discreta de Fourier y su inversa por definición."""

import numpy as np


def _validar_arreglo(valores, nombre, dimensiones):
    valores = np.asarray(valores)
    if valores.ndim != dimensiones or valores.size == 0:
        forma = (
            "un vector unidimensional no vacío"
            if dimensiones == 1
            else "una matriz bidimensional no vacía"
        )
        raise ValueError(f"{nombre} debe ser {forma}")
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
    x = _validar_arreglo(x, "x", dimensiones=1)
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
    X = _validar_arreglo(X, "X", dimensiones=1)
    cantidad = X.size
    k = np.arange(cantidad)
    x = np.empty(cantidad, dtype=np.complex128)

    for n in range(cantidad):
        x[n] = np.sum(X * np.exp(2j * np.pi * k * n / cantidad)) / cantidad

    return x


def _transformar_2d(matriz, transformada):
    filas, columnas = matriz.shape
    resultado = np.empty(matriz.shape, dtype=np.complex128)

    for fila in range(filas):
        resultado[fila, :] = transformada(matriz[fila, :])

    for columna in range(columnas):
        resultado[:, columna] = transformada(resultado[:, columna])

    return resultado


def dft2d(imagen):
    """Calcula la DFT 2D aplicando dft primero por filas y luego por columnas.

    Parámetros:
        imagen: Matriz no vacía de muestras reales o complejas finitas.

    Retorna:
        Arreglo complejo con la forma de imagen y frecuencia cero en [0, 0].
    """
    imagen = _validar_arreglo(imagen, "imagen", dimensiones=2)
    return _transformar_2d(imagen, dft)


def idft2d(F):
    """Calcula la DFT 2D inversa aplicando idft por filas y luego por columnas.

    Parámetros:
        F: Matriz no vacía de coeficientes reales o complejos finitos,
            con frecuencia cero en [0, 0].

    Retorna:
        Arreglo complejo de muestras con la forma de F. La normalización
        proviene de aplicar idft en ambos ejes.
    """
    F = _validar_arreglo(F, "F", dimensiones=2)
    return _transformar_2d(F, idft)
