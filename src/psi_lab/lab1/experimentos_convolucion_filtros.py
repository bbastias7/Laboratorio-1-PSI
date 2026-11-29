"""Experimentos de las Tareas 3 (convolución) y 4 (filtros FIR por ventana).

Genera figuras PNG y tablas CSV/Markdown en el directorio de salida:

    t3_lineal_vs_circular.png   Tarea 3.2
    t3_tiempos.png / .csv       Tarea 3.3
    t3_cruce.md                 Tarea 3.3 (longitud de cruce)
    t4_tipos.png                Tarea 4.1
    t4_ventanas.png             Tarea 4.2
    t4_tabla.md / .csv          Tarea 4.2
    t4_chirp.png                Tarea 4.3

Todas las señales son sintéticas y las semillas aleatorias son fijas.
"""

import csv
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from psi_lab.lab1.convolucion import convolucion_directa, convolucion_fft  # noqa: E402
from psi_lab.lab1.filtros import (  # noqa: E402
    filtrar,
    fir_pasaaltos,
    fir_pasabajos,
    fir_pasabanda,
    fir_rechazabanda,
    respuesta_frecuencia,
)

SEMILLA = 20240101
FS = 1000.0
FC = 100.0

# Referencias teóricas (ancho de transición normalizado a fs / N y atenuación
# mínima en la banda de rechazo) de cada ventana.
TEORIA_VENTANAS = {
    "rect": (0.9, 21.0),
    "hamming": (3.3, 53.0),
    "hann": (3.1, 44.0),
}


def _db(H):
    return 20 * np.log10(np.maximum(np.abs(H), 1e-12))


def _guardar_figura(fig, ruta):
    fig.tight_layout()
    fig.savefig(ruta, dpi=130)
    plt.close(fig)


def _escribir_csv(ruta, encabezado, filas):
    with open(ruta, "w", newline="", encoding="utf-8") as archivo:
        escritor = csv.writer(archivo)
        escritor.writerow(encabezado)
        escritor.writerows(filas)


# --------------------------------------------------------------- Tarea 3.2


def experimento_lineal_vs_circular(salida):
    """Compara convolución lineal y circular de x (64 muestras) y h (24).

    La convolución circular de longitud N = 64 es la lineal (longitud
    N + M - 1 = 87) con su cola de M - 1 = 23 muestras plegada módulo N sobre
    el inicio: aliasing temporal.
    """
    n = 64
    x = np.zeros(n)
    x[48:58] = 1.0
    h = 0.85 ** np.arange(24)

    lineal = convolucion_fft(x, h)
    circular = convolucion_fft(x, h, rellenar=False)
    cola = lineal[n:]
    plegada = lineal[:n].copy()
    plegada[: cola.size] += cola
    error = float(np.max(np.abs(plegada - circular)))
    if error > 1e-9:
        raise RuntimeError(f"la circular no coincide con la lineal plegada: {error}")

    fig, ejes = plt.subplots(3, 1, figsize=(8, 8), sharex=True)
    ejes[0].stem(np.arange(lineal.size), lineal, basefmt=" ")
    ejes[0].axvline(n - 0.5, color="tab:red", ls="--")
    ejes[0].set_title(f"Convolución lineal (longitud N + M - 1 = {lineal.size})")
    ejes[0].annotate(
        "cola (M - 1 = 23 muestras)\nfuera de la ventana de N = 64",
        xy=(n + 10, lineal[n + 10]),
        xytext=(n - 25, 0.8 * lineal.max()),
        arrowprops={"arrowstyle": "->"},
    )

    ejes[1].stem(np.arange(n), cola_a_ventana(cola, n), basefmt=" ", linefmt="C1-", markerfmt="C1o")
    ejes[1].set_title("Cola de la lineal plegada módulo N sobre el inicio")

    ejes[2].stem(np.arange(n), circular, basefmt=" ", linefmt="C2-", markerfmt="C2o")
    ejes[2].plot(np.arange(n), lineal[:n], "k.", ms=4, label="lineal (primeras N)")
    ejes[2].set_title("Convolución circular (rellenar=False) = lineal[:N] + cola plegada")
    ejes[2].annotate(
        "aliasing temporal:\nla cola reaparece al inicio",
        xy=(8, circular[8]),
        xytext=(18, 0.9 * circular.max()),
        arrowprops={"arrowstyle": "->"},
    )
    ejes[2].legend(loc="upper right")
    ejes[2].set_xlabel("n (muestras)")
    _guardar_figura(fig, salida / "t3_lineal_vs_circular.png")
    return [salida / "t3_lineal_vs_circular.png"]


def cola_a_ventana(cola, n):
    """Coloca la cola (índices >= n) en las posiciones n mod N, el resto en cero."""
    y = np.zeros(n)
    y[: cola.size] = cola
    return y


# --------------------------------------------------------------- Tarea 3.3


def _mediana_tiempo(funcion, repeticiones):
    tiempos = []
    for _ in range(repeticiones):
        inicio = time.perf_counter()
        funcion()
        tiempos.append(time.perf_counter() - inicio)
    return float(np.median(tiempos))


def _cruce(longitudes, t_directa, t_fft):
    """Menor M desde el cual la FFT es más rápida en todas las longitudes
    medidas, con interpolación log-log entre el último punto desfavorable y
    el primero favorable. Retorna None si no hay cruce."""
    favorable = np.asarray(t_fft) < np.asarray(t_directa)
    if not favorable[-1]:
        return None
    i = len(favorable) - 1
    while i > 0 and favorable[i - 1]:
        i -= 1
    if i == 0:
        return float(longitudes[0])
    # log(t_directa / t_fft) cambia de signo entre i - 1 e i.
    r0 = np.log(t_directa[i - 1] / t_fft[i - 1])
    r1 = np.log(t_directa[i] / t_fft[i])
    u = -r0 / (r1 - r0)
    log_m = np.log(longitudes[i - 1]) + u * (np.log(longitudes[i]) - np.log(longitudes[i - 1]))
    return float(np.exp(log_m))


def experimento_tiempos(salida, rapido=False):
    """Mide el tiempo de convolucion_directa y convolucion_fft frente a M.

    La señal tiene N = 4096 muestras (1024 en modo rápido) y M recorre una
    grilla logarítmica entre 2 y N. Se reporta la mediana de varias
    repeticiones medidas con time.perf_counter.
    """
    rng = np.random.default_rng(SEMILLA)
    n = 1024 if rapido else 4096
    puntos = 8 if rapido else 24
    repeticiones = 2 if rapido else 7
    x = rng.standard_normal(n)
    longitudes = np.unique(np.round(np.logspace(np.log10(2), np.log10(n), puntos)).astype(int))

    t_directa, t_fft = [], []
    for m in longitudes:
        h = rng.standard_normal(int(m))
        t_directa.append(_mediana_tiempo(lambda: convolucion_directa(x, h), repeticiones))
        t_fft.append(_mediana_tiempo(lambda: convolucion_fft(x, h), repeticiones))

    _escribir_csv(
        salida / "t3_tiempos.csv",
        ["M", "t_directa_ms", "t_fft_ms"],
        [(int(m), f"{1e3 * a:.4f}", f"{1e3 * b:.4f}") for m, a, b in zip(longitudes, t_directa, t_fft)],
    )

    fig, eje = plt.subplots(figsize=(7, 4.5))
    eje.loglog(longitudes, 1e3 * np.array(t_directa), "o-", label="convolucion_directa  O(N·M)")
    eje.loglog(longitudes, 1e3 * np.array(t_fft), "s-", label="convolucion_fft  O(L log L)")
    cruce = _cruce(longitudes, t_directa, t_fft)
    if cruce is not None:
        eje.axvline(cruce, color="gray", ls="--", label=f"cruce M ≈ {cruce:.0f}")
    eje.set_xlabel("longitud del filtro M")
    eje.set_ylabel("tiempo (ms, mediana)")
    eje.set_title(f"Tiempo de convolución con x de {n} muestras")
    eje.grid(True, which="both", alpha=0.3)
    eje.legend()
    _guardar_figura(fig, salida / "t3_tiempos.png")

    if cruce is None:
        texto = f"No se observó cruce en la grilla (M entre 2 y {n}) con N = {n}.\n"
    else:
        texto = (
            f"Con N = {n} muestras, la convolución por FFT es más rápida que la "
            f"directa a partir de M ≈ {cruce:.0f} coeficientes "
            "(interpolación log-log entre los dos puntos de la grilla que "
            "encierran el cambio de signo).\n"
        )
    (salida / "t3_cruce.md").write_text("# Cruce directa vs FFT\n\n" + texto, encoding="utf-8")
    return [salida / "t3_tiempos.png", salida / "t3_tiempos.csv", salida / "t3_cruce.md"]


# --------------------------------------------------------------- Tarea 4.1


def experimento_tipos(salida):
    """Respuesta en magnitud (dB) de los cuatro tipos de filtro por inversión espectral."""
    n_coef = 101
    disenos = {
        f"pasabajos fc = {FC:.0f} Hz": fir_pasabajos(FC, FS, n_coef),
        f"pasaaltos fc = {FC:.0f} Hz": fir_pasaaltos(FC, FS, n_coef),
        "pasabanda 150–300 Hz": fir_pasabanda(150, 300, FS, n_coef),
        "rechazabanda 150–300 Hz": fir_rechazabanda(150, 300, FS, n_coef),
    }
    fig, ejes = plt.subplots(2, 2, figsize=(10, 6), sharex=True, sharey=True)
    for eje, (nombre, h) in zip(ejes.ravel(), disenos.items()):
        f, H = respuesta_frecuencia(h, FS)
        eje.plot(f, _db(H))
        eje.set_title(nombre)
        eje.set_ylim(-100, 5)
        eje.grid(True, alpha=0.3)
    for eje in ejes[1]:
        eje.set_xlabel("frecuencia (Hz)")
    for eje in ejes[:, 0]:
        eje.set_ylabel("|H| (dB)")
    fig.suptitle(f"Filtros FIR de {n_coef} coeficientes, ventana de Hamming, fs = {FS:.0f} Hz")
    _guardar_figura(fig, salida / "t4_tipos.png")
    return [salida / "t4_tipos.png"]


# --------------------------------------------------------------- Tarea 4.2


def medir_transicion(frecuencias, H, fc):
    """Mide ancho de transición y atenuación de un pasabajos.

    Definiciones:
        f_p: primera frecuencia donde |H| < -1 dB (fin de la banda de paso).
        f_r: primer mínimo local de |H| por encima de fc (primer nulo, inicio
            de los lóbulos laterales de la banda de rechazo). Si |H| decrece
            sin mínimo hasta Nyquist, f_r = fs / 2.
        Δf = f_r - f_p.
        A_r = -max_{f >= f_r} 20 log10 |H(f)| (atenuación mínima de la banda
            de rechazo).

    Retorna:
        (f_p, f_r, delta_f, A_r) con frecuencias en Hz y A_r en dB.
    """
    magnitud = np.abs(H)
    db = _db(H)
    f_p = float(frecuencias[np.argmax(db < -1.0)])

    inicio = int(np.searchsorted(frecuencias, fc, side="right"))
    candidatos = np.arange(max(inicio, 1), len(magnitud) - 1)
    minimos = candidatos[
        (magnitud[candidatos] < magnitud[candidatos - 1])
        & (magnitud[candidatos] <= magnitud[candidatos + 1])
    ]
    indice_r = int(minimos[0]) if minimos.size else len(magnitud) - 1
    f_r = float(frecuencias[indice_r])
    atenuacion = float(-np.max(db[indice_r:]))
    return f_p, f_r, f_r - f_p, atenuacion


def experimento_ventanas(salida):
    """Pasabajos fc = 100 Hz para n_coef ∈ {21, 51, 101, 201} y tres ventanas.

    Se grafica |H| en dB (un subgráfico por ventana) y se tabulan las
    magnitudes medidas con medir_transicion sobre una grilla de 16384
    frecuencias, junto con las referencias teóricas de cada ventana.
    """
    tamanos = (21, 51, 101, 201)
    ventanas = ("rect", "hamming", "hann")
    fig, ejes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
    filas = []
    for eje, nombre in zip(ejes, ventanas):
        ancho_teorico, atenuacion_teorica = TEORIA_VENTANAS[nombre]
        for n_coef in tamanos:
            h = fir_pasabajos(FC, FS, n_coef, nombre)
            f, H = respuesta_frecuencia(h, FS, n=16384)
            eje.plot(f, _db(H), label=f"N = {n_coef}", lw=1)
            f_p, f_r, ancho, atenuacion = medir_transicion(f, H, FC)
            filas.append(
                (
                    nombre,
                    n_coef,
                    f_p,
                    f_r,
                    ancho,
                    ancho * n_coef / FS,
                    atenuacion,
                    ancho_teorico * FS / n_coef,
                    atenuacion_teorica,
                )
            )
        eje.set_title(f"Ventana {nombre}")
        eje.set_xlabel("frecuencia (Hz)")
        eje.set_ylim(-120, 5)
        eje.grid(True, alpha=0.3)
        eje.legend()
    ejes[0].set_ylabel("|H| (dB)")
    fig.suptitle(f"Pasabajos fc = {FC:.0f} Hz, fs = {FS:.0f} Hz")
    _guardar_figura(fig, salida / "t4_ventanas.png")

    encabezado = [
        "ventana",
        "N",
        "f_p (Hz)",
        "f_r (Hz)",
        "Δf medido (Hz)",
        "Δf·N/fs medido",
        "A_r medida (dB)",
        "Δf teórico (Hz)",
        "A_r teórica (dB)",
    ]
    formato = [
        (v, n, f"{p:.1f}", f"{r:.1f}", f"{d:.1f}", f"{dn:.2f}", f"{a:.1f}", f"{dt:.1f}", f"{at:.0f}")
        for v, n, p, r, d, dn, a, dt, at in filas
    ]
    _escribir_csv(salida / "t4_tabla.csv", encabezado, formato)

    lineas = ["| " + " | ".join(encabezado) + " |", "|" + "---|" * len(encabezado)]
    lineas += ["| " + " | ".join(str(c) for c in fila) + " |" for fila in formato]
    nota = (
        "\nDefiniciones: f_p = primera frecuencia con |H| < -1 dB; f_r = primer "
        "mínimo local de |H| por encima de fc; Δf = f_r - f_p; A_r = atenuación "
        "mínima para f ≥ f_r. Referencias teóricas: Δf ≈ 0.9 fs/N y 21 dB "
        "(rect), 3.1 fs/N y 44 dB (Hann), 3.3 fs/N y 53 dB (Hamming); "
        f"fc = {FC:.0f} Hz, fs = {FS:.0f} Hz.\n"
    )
    (salida / "t4_tabla.md").write_text("\n".join(lineas) + "\n" + nota, encoding="utf-8")
    return [salida / "t4_ventanas.png", salida / "t4_tabla.csv", salida / "t4_tabla.md"]


# --------------------------------------------------------------- Tarea 4.3


def experimento_chirp(salida):
    """Chirp lineal de 0 a 500 Hz (T = 2 s) filtrado con un pasabajos de 100 Hz.

    La frecuencia instantánea es f(t) = 250 t, de modo que f = fc en
    t = 0.4 s. La envolvente se estima rectificando y filtrando con un
    pasabajos de 20 Hz (el valor medio de |A sen| es 2A/π), y se compara con
    la ganancia teórica |H(f(t))|. Los extremos de la señal filtrada
    muestran el transitorio de la convolución con ceros fuera de la señal.
    """
    duracion = 2.0
    n_coef = 101
    t = np.arange(int(FS * duracion)) / FS
    pendiente = 500.0 / duracion
    x = np.sin(2 * np.pi * 0.5 * pendiente * t**2)

    h = fir_pasabajos(FC, FS, n_coef)
    y = filtrar(x, h)
    envolvente = (np.pi / 2) * filtrar(np.abs(y), fir_pasabajos(20.0, FS, n_coef))

    f_inst = pendiente * t
    f_resp, H = respuesta_frecuencia(h, FS)
    ganancia = np.interp(f_inst, f_resp, np.abs(H))

    ancho = 3.3 * FS / n_coef
    t_corte = FC / pendiente
    banda = ((FC - ancho / 2) / pendiente, (FC + ancho / 2) / pendiente)

    fig, ejes = plt.subplots(3, 1, figsize=(9, 8.5), sharex=True)
    ejes[0].plot(t, x, lw=0.6)
    ejes[0].set_title("Chirp original (0 → 500 Hz)")
    ejes[1].plot(t, y, lw=0.6, color="tab:orange")
    ejes[1].set_title(f"Salida del pasabajos fc = {FC:.0f} Hz, {n_coef} coeficientes")
    ejes[2].plot(t, envolvente, label="envolvente medida (rectificar + pasabajos)")
    ejes[2].plot(t, ganancia, "--", label="|H(f(t))| teórica")
    ejes[2].set_title("Envolvente de la salida")
    ejes[2].set_xlabel("t (s)")
    ejes[2].legend(loc="upper right")
    for eje in ejes:
        eje.axvspan(*banda, color="tab:red", alpha=0.15)
        eje.axvline(t_corte, color="tab:red", ls="--", lw=1)
        eje.grid(True, alpha=0.3)
    ejes[1].annotate(
        f"f(t) = fc = {FC:.0f} Hz\nen t = {t_corte:.1f} s\n(banda de transición sombreada)",
        xy=(t_corte, 0.5),
        xytext=(0.7, 0.55),
        arrowprops={"arrowstyle": "->"},
    )
    eje_f = ejes[0].secondary_xaxis("top", functions=(lambda s: pendiente * s, lambda f: f / pendiente))
    eje_f.set_xlabel("frecuencia instantánea f(t) = 250·t (Hz)")
    _guardar_figura(fig, salida / "t4_chirp.png")
    return [salida / "t4_chirp.png"]


# --------------------------------------------------------------- Entrada


def ejecutar(salida, rapido=False):
    """Ejecuta todos los experimentos y escribe sus resultados en salida.

    Parámetros:
        salida: Directorio de salida (se crea si no existe).
        rapido: Si es verdadero reduce la grilla y las repeticiones de la
            medición de tiempos (pruebas de humo).

    Retorna:
        Lista de rutas de los archivos generados.
    """
    salida = Path(salida)
    salida.mkdir(parents=True, exist_ok=True)
    archivos = []
    archivos += experimento_lineal_vs_circular(salida)
    archivos += experimento_tiempos(salida, rapido=rapido)
    archivos += experimento_tipos(salida)
    archivos += experimento_ventanas(salida)
    archivos += experimento_chirp(salida)
    return archivos
