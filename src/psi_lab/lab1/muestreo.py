"""Muestreo uniforme y frecuencia aparente de una señal senoidal."""

import numpy as np


def muestrear(fun, fs, duracion):
    """Evalúa una señal en los instantes t = n / fs, comenzando en cero.

    Parámetros:
        fun: Función que recibe el arreglo de tiempos y devuelve un valor
            por instante o un escalar si la señal es constante.
        fs: Frecuencia de muestreo positiva, en Hz.
        duracion: Duración positiva de la señal, en segundos.

    Retorna:
        (t, x): Arreglos de instantes en segundos y valores de la señal.
        Su longitud es fs * duracion redondeado al entero más cercano,
        con los empates redondeados al entero par.
    """
    if not callable(fun):
        raise TypeError("fun debe ser una función invocable")
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("fs debe ser positiva y finita")
    if not np.isfinite(duracion) or duracion <= 0:
        raise ValueError("duracion debe ser positiva y finita")

    cantidad = int(np.rint(fs * duracion))
    t = np.arange(cantidad) / fs
    x = np.asarray(fun(t))
    if x.ndim == 0:
        x = np.full(t.shape, x)
    if x.shape != t.shape:
        raise ValueError("fun debe devolver un valor por instante o un escalar")
    return t, x


def frecuencia_alias(f, fs):
    """Calcula la frecuencia aparente de una senoidal muestreada.

    Parámetros:
        f: Frecuencia original finita, en Hz.
        fs: Frecuencia de muestreo positiva y finita, en Hz.

    Retorna:
        La frecuencia aparente en Hz, entre cero y fs / 2, inclusive.
    """
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("fs debe ser positiva y finita")
    if not np.isfinite(f):
        raise ValueError("f debe ser finita")

    residuo = np.remainder(np.abs(f), fs)
    return np.minimum(residuo, fs - residuo)
