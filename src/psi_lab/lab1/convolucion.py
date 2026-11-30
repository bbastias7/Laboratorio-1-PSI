"""Convolución lineal directa y mediante FFT radix-2 implementada con NumPy."""

import numpy as np

from psi_lab.lab1.dft import dft


def _validar_vector(valores, nombre):
    valores = np.asarray(valores)
    if valores.ndim != 1 or valores.size == 0:
        raise ValueError(f"{nombre} debe ser un vector unidimensional no vacío")
    if valores.dtype.kind not in "biufc":
        raise TypeError(f"{nombre} debe contener valores numéricos reales o complejos")
    if not np.isfinite(valores).all():
        raise ValueError(f"{nombre} debe contener solo valores finitos")
    return valores


def _es_potencia_de_dos(n):
    return n >= 1 and (n & (n - 1)) == 0


def _siguiente_potencia_de_dos(n):
    return 1 << (int(n) - 1).bit_length()


def _permutacion_bit_reverso(n):
    """Índices que ordenan n = 2**b muestras en orden de bits invertidos."""
    bits = n.bit_length() - 1
    indices = np.arange(n)
    inverso = np.zeros(n, dtype=np.int64)
    for bit in range(bits):
        inverso |= ((indices >> bit) & 1) << (bits - 1 - bit)
    return inverso


def fft_radix2(x):
    """Calcula la DFT con la FFT radix-2 por decimación en el tiempo.

    El algoritmo ordena las muestras con la permutación de bits invertidos y
    combina bloques de tamaño 2, 4, ..., N con mariposas
    ``X[k] = par[k] + w * impar[k]`` y ``X[k + size/2] = par[k] - w * impar[k]``,
    donde ``w = exp(-2j * pi * k / size)``. Cada etapa se vectoriza con NumPy
    y el costo total es O(N log N).

    Si N no es potencia de dos se recurre a ``psi_lab.lab1.dft.dft``, de
    costo O(N^2).

    Parámetros:
        x: Vector no vacío de N muestras reales o complejas finitas.

    Retorna:
        Arreglo complejo de N coeficientes, en orden k = 0, ..., N - 1.
    """
    x = _validar_vector(x, "x")
    n = x.size
    if not _es_potencia_de_dos(n):
        return dft(x)

    a = x[_permutacion_bit_reverso(n)].astype(np.complex128)
    tam = 2
    while tam <= n:
        mitad = tam // 2
        bloques = a.reshape(-1, tam)
        giro = np.exp(-2j * np.pi * np.arange(mitad) / tam)
        par = bloques[:, :mitad]
        impar = bloques[:, mitad:] * giro
        a = np.concatenate((par + impar, par - impar), axis=1).reshape(-1)
        tam *= 2
    return a


def ifft_radix2(X):
    """Calcula la DFT inversa con la identidad ifft(X) = conj(fft(conj(X))) / N.

    Parámetros:
        X: Vector no vacío de N coeficientes reales o complejos finitos.

    Retorna:
        Arreglo complejo de N muestras, en orden n = 0, ..., N - 1.
    """
    X = _validar_vector(X, "X")
    return np.conj(fft_radix2(np.conj(X))) / X.size


def _tipo_resultado(x, h):
    if x.dtype.kind == "c" or h.dtype.kind == "c":
        return np.complex128
    return np.float64


def convolucion_directa(x, h):
    """Calcula la convolución lineal y[n] = sum_k h[k] * x[n - k] por definición.

    Se recorre la secuencia más corta y se acumula ``y[k:k+N] += h[k] * x``
    (la convolución es conmutativa), con costo O(N * M).

    Parámetros:
        x: Vector no vacío de N muestras reales o complejas finitas.
        h: Vector no vacío de M coeficientes reales o complejos finitos.

    Retorna:
        Arreglo de longitud N + M - 1. Es real (float64) si x y h son reales
        y complejo (complex128) en otro caso.
    """
    x = _validar_vector(x, "x")
    h = _validar_vector(h, "h")
    tipo = _tipo_resultado(x, h)
    largo, corto = (x, h) if x.size >= h.size else (h, x)
    largo = largo.astype(tipo)

    y = np.zeros(x.size + h.size - 1, dtype=tipo)
    for k in range(corto.size):
        y[k : k + largo.size] += corto[k] * largo
    return y


def convolucion_fft(x, h, rellenar=True):
    """Calcula la convolución mediante el teorema de convolución.

    Con ``rellenar=True`` (predeterminado) ambas secuencias se completan con
    ceros hasta la menor potencia de dos nfft >= N + M - 1, se multiplican
    sus espectros y se invierte la transformada. Como nfft >= N + M - 1 no
    hay aliasing temporal y el resultado coincide con la convolución lineal.

    Con ``rellenar=False`` NO se amplía la longitud: solo la secuencia más
    corta se completa con ceros hasta nfft = max(N, M) y se devuelve la
    convolución circular de longitud max(N, M). Los términos de la cola
    lineal (índices >= nfft) se pliegan módulo nfft sobre el inicio. Esta
    opción existe para comparar convolución lineal y circular (Tarea 3.2).

    Parámetros:
        x: Vector no vacío de N muestras reales o complejas finitas.
        h: Vector no vacío de M coeficientes reales o complejos finitos.
        rellenar: Si es verdadero se calcula la convolución lineal; si es
            falso, la circular de longitud max(N, M).

    Retorna:
        Arreglo de longitud N + M - 1 (lineal) o max(N, M) (circular).
        Es real si x y h son reales y complejo en otro caso.
    """
    x = _validar_vector(x, "x")
    h = _validar_vector(h, "h")
    real = _tipo_resultado(x, h) == np.float64
    longitud_lineal = x.size + h.size - 1

    if rellenar:
        nfft = _siguiente_potencia_de_dos(longitud_lineal)
        longitud_salida = longitud_lineal
    else:
        nfft = max(x.size, h.size)
        longitud_salida = nfft

    X = fft_radix2(np.pad(x.astype(np.complex128), (0, nfft - x.size)))
    H = fft_radix2(np.pad(h.astype(np.complex128), (0, nfft - h.size)))
    y = ifft_radix2(X * H)[:longitud_salida]
    return y.real.copy() if real else y
