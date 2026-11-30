"""Filtros FIR por ventana: diseño, respuesta en frecuencia y filtrado."""

import numpy as np

from psi_lab.lab1.convolucion import convolucion_directa, convolucion_fft

# Longitud de h a partir de la cual metodo="auto" usa la convolución por FFT.
# El cruce medido con x de 4096 muestras ocurre en M del orden de 10^3
# (véase experimentos_convolucion_filtros, tarea 3.3).
UMBRAL_FFT = 1024

_TAMANO_BLOQUE = 1024


def _validar_vector(valores, nombre):
    valores = np.asarray(valores)
    if valores.ndim != 1 or valores.size == 0:
        raise ValueError(f"{nombre} debe ser un vector unidimensional no vacío")
    if valores.dtype.kind not in "biufc":
        raise TypeError(f"{nombre} debe contener valores numéricos reales o complejos")
    if not np.isfinite(valores).all():
        raise ValueError(f"{nombre} debe contener solo valores finitos")
    return valores


def _validar_escalar(valor, nombre):
    try:
        valor = float(valor)
    except (TypeError, ValueError):
        raise TypeError(f"{nombre} debe ser un número real") from None
    if not np.isfinite(valor):
        raise ValueError(f"{nombre} debe ser finito")
    return valor


def _validar_fs(fs):
    fs = _validar_escalar(fs, "fs")
    if fs <= 0:
        raise ValueError("fs debe ser positiva")
    return fs


def _validar_n_coef(n_coef, impar=False):
    if isinstance(n_coef, bool):
        raise TypeError("n_coef debe ser un entero")
    # Se aceptan flotantes con valor entero (p. ej. 21.0) por comodidad del usuario.
    if isinstance(n_coef, (float, np.floating)):
        if not (np.isfinite(n_coef) and float(n_coef).is_integer()):
            raise TypeError("n_coef debe ser un entero")
        n_coef = int(n_coef)
    if not isinstance(n_coef, (int, np.integer)):
        raise TypeError("n_coef debe ser un entero")
    if n_coef < 1:
        raise ValueError("n_coef debe ser mayor o igual que 1")
    if impar and n_coef % 2 == 0:
        raise ValueError(
            "n_coef debe ser impar: con longitud par el filtro tiene un cero "
            "forzado en Nyquist y no puede ser pasaaltos ni rechazabanda"
        )
    return int(n_coef)


def _validar_frecuencia(valor, nombre, fs):
    valor = _validar_escalar(valor, nombre)
    if not 0 < valor < fs / 2:
        raise ValueError(f"{nombre} debe cumplir 0 < {nombre} < fs / 2")
    return valor


# Nombres alternativos habituales (NumPy y SciPy) de las mismas ventanas.
_ALIAS_VENTANA = {"rectangular": "rect", "boxcar": "rect", "hanning": "hann"}


def _generar_ventana(nombre, n):
    """Genera una ventana simétrica de n muestras.

    Parámetros:
        nombre: "rect" ("rectangular", "boxcar"), "hamming", "hann" ("hanning")
            o "blackman"; no distingue mayúsculas.
        n: Cantidad de muestras, entero mayor o igual que 1.

    Retorna:
        Arreglo de n valores reales. Para n = 1 devuelve [1.].
    """
    n = _validar_n_coef(n)
    if not isinstance(nombre, str):
        raise TypeError("nombre debe ser una cadena")
    clave = _ALIAS_VENTANA.get(nombre.strip().lower(), nombre.strip().lower())
    if clave not in ("rect", "hamming", "hann", "blackman"):
        raise ValueError(f"ventana desconocida: {nombre!r}")
    if n == 1:
        return np.ones(1)
    fase = 2 * np.pi * np.arange(n) / (n - 1)
    if clave == "rect":
        return np.ones(n)
    if clave == "hamming":
        return 0.54 - 0.46 * np.cos(fase)
    if clave == "hann":
        return 0.5 - 0.5 * np.cos(fase)
    return 0.42 - 0.5 * np.cos(fase) + 0.08 * np.cos(2 * fase)


def ventana(nombre, n):
    """Genera una ventana simétrica de n muestras (véase _generar_ventana).

    Parámetros:
        nombre: "rect" ("rectangular", "boxcar"), "hamming", "hann" ("hanning")
            o "blackman"; no distingue mayúsculas.
        n: Cantidad de muestras, entero mayor o igual que 1.

    Retorna:
        Arreglo de n valores reales. Para n = 1 devuelve [1.].
    """
    return _generar_ventana(nombre, n)


def fir_pasabajos(fc, fs, n_coef, ventana="hamming"):
    """Diseña un pasabajos FIR por truncamiento y ventaneo de la sinc ideal.

    h[n] = (2 fc / fs) * sinc(2 fc / fs * m) * w[n], con m = n - (n_coef - 1) / 2
    y sinc(u) = sin(pi u) / (pi u). Los coeficientes se normalizan para que
    la ganancia en continua sea sum(h) = 1. La respuesta al impulso es
    simétrica (fase lineal) con retardo de grupo (n_coef - 1) / 2 muestras.

    Parámetros:
        fc: Frecuencia de corte en Hz, con 0 < fc < fs / 2.
        fs: Frecuencia de muestreo positiva, en Hz.
        n_coef: Cantidad de coeficientes, entero mayor o igual que 1 (se acepta
            un flotante con valor entero, como 21.0).
        ventana: "rect", "hamming", "hann" o "blackman".

    Retorna:
        Arreglo real de n_coef coeficientes con suma 1.
    """
    fs = _validar_fs(fs)
    fc = _validar_frecuencia(fc, "fc", fs)
    n_coef = _validar_n_coef(n_coef)
    w = _generar_ventana(ventana, n_coef)

    m = np.arange(n_coef) - (n_coef - 1) / 2
    h = (2 * fc / fs) * np.sinc(2 * fc / fs * m) * w
    return h / np.sum(h)


def _delta_centrada(n_coef):
    delta = np.zeros(n_coef)
    delta[(n_coef - 1) // 2] = 1.0
    return delta


def fir_pasaaltos(fc, fs, n_coef, ventana="hamming"):
    """Diseña un pasaaltos FIR por inversión espectral del pasabajos.

    h_pa[n] = delta[n - (n_coef - 1) / 2] - h_pb[n]. Requiere n_coef impar
    (filtro tipo I): con longitud par la simetría fuerza H(fs / 2) = 0 y no
    es posible una ganancia unitaria en Nyquist.

    Parámetros:
        fc: Frecuencia de corte en Hz, con 0 < fc < fs / 2.
        fs: Frecuencia de muestreo positiva, en Hz.
        n_coef: Cantidad impar de coeficientes.
        ventana: "rect", "hamming", "hann" o "blackman".

    Retorna:
        Arreglo real de n_coef coeficientes con H(0) = 0.
    """
    n_coef = _validar_n_coef(n_coef, impar=True)
    return _delta_centrada(n_coef) - fir_pasabajos(fc, fs, n_coef, ventana)


def fir_pasabanda(f1, f2, fs, n_coef, ventana="hamming"):
    """Diseña un pasabanda FIR como diferencia de dos pasabajos.

    h_pbanda = h_pb(f2) - h_pb(f1), con 0 < f1 < f2 < fs / 2. La ganancia en
    continua es 0 y la ganancia en el centro de la banda es cercana a 1
    cuando la banda es más ancha que la banda de transición de la ventana.

    Parámetros:
        f1: Frecuencia de corte inferior en Hz.
        f2: Frecuencia de corte superior en Hz.
        fs: Frecuencia de muestreo positiva, en Hz.
        n_coef: Cantidad de coeficientes, entero mayor o igual que 1 (se acepta
            un flotante con valor entero, como 21.0).
        ventana: "rect", "hamming", "hann" o "blackman".

    Retorna:
        Arreglo real de n_coef coeficientes.
    """
    fs = _validar_fs(fs)
    f1 = _validar_frecuencia(f1, "f1", fs)
    f2 = _validar_frecuencia(f2, "f2", fs)
    if not f1 < f2:
        raise ValueError("f1 debe ser menor que f2")
    n_coef = _validar_n_coef(n_coef)
    return fir_pasabajos(f2, fs, n_coef, ventana) - fir_pasabajos(f1, fs, n_coef, ventana)


def fir_rechazabanda(f1, f2, fs, n_coef, ventana="hamming"):
    """Diseña un rechazabanda FIR por inversión espectral del pasabanda.

    h_rb[n] = delta[n - (n_coef - 1) / 2] - h_pbanda[n]. Requiere n_coef
    impar por la misma razón que fir_pasaaltos.

    Parámetros:
        f1: Frecuencia de corte inferior en Hz.
        f2: Frecuencia de corte superior en Hz.
        fs: Frecuencia de muestreo positiva, en Hz.
        n_coef: Cantidad impar de coeficientes.
        ventana: "rect", "hamming", "hann" o "blackman".

    Retorna:
        Arreglo real de n_coef coeficientes con H(0) = 1.
    """
    n_coef = _validar_n_coef(n_coef, impar=True)
    return _delta_centrada(n_coef) - fir_pasabanda(f1, f2, fs, n_coef, ventana)


def respuesta_frecuencia(h, fs, n=4096):
    """Evalúa H(f) = sum_m h[m] exp(-j 2 pi f m / fs) en n frecuencias.

    La suma se evalúa directamente (sin FFT), por bloques de frecuencias
    para acotar la memoria.

    Parámetros:
        h: Vector no vacío de coeficientes reales o complejos finitos.
        fs: Frecuencia de muestreo positiva, en Hz.
        n: Cantidad de frecuencias, entero mayor o igual que 2.

    Retorna:
        (frecuencias, H): frecuencias en Hz, equiespaciadas de 0 a fs / 2
        (Nyquist incluido), y la respuesta compleja en esas frecuencias.
    """
    h = _validar_vector(h, "h")
    fs = _validar_fs(fs)
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 2:
        raise ValueError("n debe ser un entero mayor o igual que 2")

    frecuencias = np.linspace(0.0, fs / 2, int(n))
    indices = np.arange(h.size)
    H = np.empty(int(n), dtype=np.complex128)
    for inicio in range(0, int(n), _TAMANO_BLOQUE):
        f = frecuencias[inicio : inicio + _TAMANO_BLOQUE]
        fase = np.exp(-2j * np.pi * np.outer(f, indices) / fs)
        H[inicio : inicio + f.size] = fase @ h
    return frecuencias, H


def filtrar(x, h, metodo="auto"):
    """Aplica el FIR h a x compensando el retardo de grupo.

    Se calcula la convolución lineal completa y se recorta
    y[d : d + len(x)] con d = (len(h) - 1) // 2, de modo que la salida tiene
    la misma longitud que x. Si len(h) es par el retardo (len(h) - 1) / 2 es
    semientero y se compensa solo su parte entera (piso).

    Parámetros:
        x: Señal de entrada, vector no vacío.
        h: Coeficientes del filtro, vector no vacío.
        metodo: "directa", "fft" o "auto" (FFT si len(h) >= UMBRAL_FFT).

    Retorna:
        Arreglo de la misma longitud que x.
    """
    x = _validar_vector(x, "x")
    h = _validar_vector(h, "h")
    if metodo == "auto":
        metodo = "fft" if h.size >= UMBRAL_FFT else "directa"
    if metodo == "directa":
        completa = convolucion_directa(x, h)
    elif metodo == "fft":
        completa = convolucion_fft(x, h)
    else:
        raise ValueError('metodo debe ser "auto", "directa" o "fft"')

    retardo = (h.size - 1) // 2
    return completa[retardo : retardo + x.size]
