"""Transformada discreta de Fourier y su inversa por definición."""

from numbers import Real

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


def espectro(x, fs, ventana="rect", nfft=None):
    """Calcula el espectro de amplitud unilateral de una señal real.

    Parámetros:
        x: Vector no vacío de N muestras reales, numéricas y finitas.
        fs: Frecuencia de muestreo positiva y finita, en Hz.
        ventana: Nombre de la ventana simétrica: "rect", "hann" o "hamming".
        nfft: Longitud entera de la DFT, mayor o igual que N. Si es None,
            usa N. Una longitud mayor rellena con ceros al final.

    Retorna:
        (freqs, amp): Vectores de longitud nfft // 2 + 1 (N // 2 + 1
        si nfft es None), con frecuencias en Hz y amplitudes en escala
        lineal. La amplitud se normaliza por la suma de la ventana.
        Lanza ValueError si dicha suma es cero.
    """
    x = _validar_arreglo(x, "x", dimensiones=1)
    if np.iscomplexobj(x):
        raise TypeError("x debe contener solo valores reales")
    if not isinstance(fs, Real) or isinstance(fs, (bool, np.timedelta64)):
        raise TypeError("fs debe ser un número real")
    if not isinstance(fs, np.floating):
        try:
            fs = float(fs)
        except OverflowError:
            raise ValueError("fs debe ser representable como frecuencia finita") from None
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("fs debe ser positiva y finita")
    if not isinstance(ventana, str):
        raise TypeError("ventana debe ser una cadena")
    if ventana not in ("rect", "hann", "hamming"):
        raise ValueError('ventana debe ser "rect", "hann" o "hamming"')

    cantidad = x.size
    longitud_dft = cantidad
    if nfft is not None:
        if not isinstance(nfft, (int, np.integer)) or isinstance(
            nfft, (bool, np.timedelta64)
        ):
            raise TypeError("nfft debe ser un entero")
        longitud_dft = int(nfft)
        if longitud_dft < cantidad:
            raise ValueError("nfft debe ser mayor o igual que la cantidad de muestras")

    # filtros importa convolucion, que a su vez importa dft.
    from psi_lab.lab1.filtros import ventana as generar_ventana

    w = generar_ventana(ventana, cantidad)
    suma_ventana = np.sum(w)
    if suma_ventana == 0:
        raise ValueError("la suma de los coeficientes de la ventana no puede ser cero")

    enventanada = x * w
    if longitud_dft > cantidad:
        enventanada = np.pad(enventanada, (0, longitud_dft - cantidad))

    ultimo_bin = longitud_dft // 2
    X = dft(enventanada)[: ultimo_bin + 1]
    amp = np.abs(X) / suma_ventana
    # El último bin tiene pareja negativa únicamente si la longitud es impar.
    fin_duplicacion = ultimo_bin + longitud_dft % 2
    amp[1:fin_duplicacion] *= 2

    freqs = (np.arange(ultimo_bin + 1) / longitud_dft) * fs
    return freqs, amp
