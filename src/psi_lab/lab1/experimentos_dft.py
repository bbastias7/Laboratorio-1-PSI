"""Genera las tablas y figuras de los experimentos de la Tarea 2."""

import argparse
import csv
import time
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from psi_lab.lab1.dft import dft, espectro
from psi_lab.lab1.muestreo import muestrear

_FS = 1000
_DURACIONES = (0.25, 0.5, 1, 2)
_TAMANOS_BENCHMARK = tuple(2**exponente for exponente in range(4, 13))
_PISO_AMPLITUD = 1e-8


def _escribir_csv(ruta, filas):
    with ruta.open("w", newline="", encoding="utf-8") as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=list(filas[0]))
        escritor.writeheader()
        escritor.writerows(filas)
    return ruta


def _guardar_resultados(salida, nombre, filas, figura):
    salida = Path(salida)
    salida.mkdir(parents=True, exist_ok=True)
    tabla = _escribir_csv(salida / f"{nombre}.csv", filas)
    imagen = salida / f"{nombre}.png"
    figura.savefig(imagen, dpi=300, format="png")
    return [tabla, imagen]


def _medir(transformada, x, lotes):
    transformada(x)
    inicio = time.perf_counter()
    transformada(x)
    estimacion = time.perf_counter() - inicio
    # Agrupar transformadas breves para reducir el efecto de leer el reloj.
    por_lote = int(np.clip(0.005 / max(estimacion, 1e-9), 1, 2048))
    tiempos = []
    for _ in range(lotes):
        inicio = time.perf_counter()
        for _ in range(por_lote):
            transformada(x)
        transcurrido = time.perf_counter() - inicio
        tiempos.append(transcurrido / por_lote)
    q1, mediana, q3 = np.quantile(tiempos, [0.25, 0.5, 0.75])
    return mediana, q1, q3, lotes * por_lote


def experimento_benchmark(
    salida: Path, *, tamanos=_TAMANOS_BENCHMARK, lotes=7
) -> list[Path]:
    """Compara tiempos de DFT y FFT y devuelve dos CSV y un PNG.

    Los tamaños se indican en muestras y los lotes son mediciones por tamaño
    y algoritmo. El ajuste log-log requiere al menos dos tamaños distintos.
    """
    tamanos = tuple(tamanos)
    if len(set(tamanos)) < 2 or min(tamanos) < 2 or lotes < 1:
        raise ValueError("se requieren dos tamaños distintos de al menos 2 y un lote o más")

    rng = np.random.default_rng(13318)
    filas = []
    for n in tamanos:
        x = rng.standard_normal(n)
        directa, directa_q1, directa_q3, rep_dft = _medir(dft, x, lotes)
        rapida, rapida_q1, rapida_q3, rep_fft = _medir(np.fft.fft, x, lotes)
        filas.append(
            dict(
                muestras=n,
                dft_s=directa, fft_s=rapida, aceleracion=directa / rapida,
                repeticiones_dft=rep_dft, repeticiones_fft=rep_fft, lotes=lotes,
                dft_q1_s=directa_q1, dft_q3_s=directa_q3,
                fft_q1_s=rapida_q1, fft_q3_s=rapida_q3,
            )
        )

    n = np.array([fila["muestras"] for fila in filas], dtype=float)
    tiempos_dft = np.array([fila["dft_s"] for fila in filas])
    tiempos_fft = np.array([fila["fft_s"] for fila in filas])
    log_n = np.log(n)
    pendiente_dft = np.polyfit(log_n, np.log(tiempos_dft), 1)[0]
    pendiente_fft = np.polyfit(log_n, np.log(tiempos_fft), 1)[0]
    referencia_fft = n * log_n

    figura = Figure(figsize=(8, 5), layout="constrained")
    eje = figura.subplots()
    eje.loglog(n, tiempos_dft, "o-", label=f"DFT directa (pendiente {pendiente_dft:.2f})")
    eje.loglog(n, tiempos_fft, "s-", label=f"FFT de NumPy (pendiente {pendiente_fft:.2f})")
    mayor = np.argmax(n)
    eje.loglog(
        n, tiempos_dft[mayor] * (n / n[mayor]) ** 2,
        ":", color="C0", label=r"Referencia $N^2$",
    )
    eje.loglog(
        n, tiempos_fft[mayor] * referencia_fft / referencia_fft[mayor],
        ":", color="C1", label=r"Referencia $Nlog N$",
    )
    eje.set(
        title="Tiempos de DFT directa y FFT",
        xlabel="Cantidad de muestras", ylabel="Tiempo por llamada (s)",
    )
    eje.grid(which="both", alpha=0.25)
    eje.legend()

    archivos = _guardar_resultados(salida, "t2_benchmark_dft_fft", filas, figura)
    ajustes = [
        dict(algoritmo="dft", pendiente_medida=pendiente_dft, pendiente_referencia=2.0),
        dict(
            algoritmo="fft", pendiente_medida=pendiente_fft,
            pendiente_referencia=np.polyfit(log_n, np.log(referencia_fft), 1)[0],
        ),
    ]
    archivos.append(_escribir_csv(Path(salida) / "t2_benchmark_pendientes.csv", ajustes))
    return archivos


def _muestras_tonos_cercanos(duracion):
    _, x = muestrear(
        lambda t: np.cos(2 * np.pi * 50 * t) + np.cos(2 * np.pi * 52 * t),
        _FS, duracion,
    )
    return x


def _maximos_locales(amplitudes):
    # Evita que el redondeo convierta una meseta en un máximo estricto.
    centro = amplitudes[1:-1]
    vecinos = np.maximum(amplitudes[:-2], amplitudes[2:])
    return np.flatnonzero(centro - vecinos > 1e-12) + 1


def _resumir_resolucion(cantidad, longitud_dft, freqs, amp):
    region = (freqs >= 48) & (freqs <= 54)
    destacados = region & (amp >= 0.5 * amp[region].max())
    maximos = _maximos_locales(amp)
    picos = maximos[destacados[maximos]]
    valle_db = None
    separados = False
    if picos.size == 2:
        primero, segundo = picos
        valle = amp[primero + 1 : segundo].min()
        menor_pico = min(amp[primero], amp[segundo])
        separados = bool(valle <= menor_pico * 10 ** (-3 / 20))
        valle_db = 20 * np.log10(valle / menor_pico) if valle > 0 else -np.inf

    return dict(
        duracion_s=cantidad / _FS, fs_hz=_FS, muestras_originales=cantidad,
        nfft=longitud_dft, ceros_agregados=longitud_dft - cantidad,
        separacion_bins_hz=_FS / longitud_dft, inversa_duracion_hz=_FS / cantidad,
        bins_destacados_hz=";".join(f"{f:g}" for f in freqs[destacados]),
        picos_hz=";".join(f"{f:g}" for f in freqs[picos]),
        amplitudes_picos=";".join(f"{a:.12g}" for a in amp[picos]),
        valle_relativo_db=valle_db, dos_picos_distinguibles=separados,
    )


def _marcar_tonos_cercanos(eje):
    for frecuencia in (50, 52):
        eje.axvline(frecuencia, color="0.4", linestyle=":", linewidth=1, zorder=0)
    eje.set(xlim=(44, 58), ylim=(0, 1.4))
    eje.grid(alpha=0.2)


def experimento_resolucion(salida: Path) -> list[Path]:
    """Compara 50 y 52 Hz para cuatro duraciones y devuelve un CSV y un PNG.

    Se requieren dos máximos entre 48 y 54 Hz, cada uno de al menos la mitad
    del mayor nivel de la región, y un valle de 3 dB o más bajo el menor pico.
    """
    figura = Figure(figsize=(9, 6), layout="constrained")
    ejes = figura.subplots(2, 2, sharex=True, sharey=True)
    filas = []
    for duracion, eje in zip(_DURACIONES, ejes.flat):
        x = _muestras_tonos_cercanos(duracion)
        freqs, amp = espectro(x, _FS, ventana="rect")
        fila = _resumir_resolucion(x.size, x.size, freqs, amp)
        filas.append(fila)
        eje.plot(freqs, amp, "o-", markersize=4)
        _marcar_tonos_cercanos(eje)
        paso = fila["separacion_bins_hz"]
        eje.set_title(f"T = {duracion:g} s · paso {paso:g} Hz")
    figura.suptitle("Resolución de los tonos de 50 y 52 Hz")
    figura.supxlabel("Frecuencia (Hz)")
    figura.supylabel("Amplitud lineal")
    return _guardar_resultados(salida, "t2_resolucion", filas, figura)


def experimento_zero_padding(salida: Path) -> list[Path]:
    """Compara N y 8N puntos para las mismas muestras de 0,25 s."""
    x = _muestras_tonos_cercanos(0.25)
    originales, amp_original = espectro(x, _FS, ventana="rect", nfft=x.size)
    longitud_dft = 8 * x.size
    densas, amp_densa = espectro(x, _FS, ventana="rect", nfft=longitud_dft)
    filas = [
        _resumir_resolucion(x.size, x.size, originales, amp_original),
        _resumir_resolucion(x.size, longitud_dft, densas, amp_densa),
    ]

    figura = Figure(figsize=(8, 4.5), layout="constrained")
    eje = figura.subplots()
    eje.plot(
        densas, amp_densa, "o-", markersize=3, label=f"Rejilla densa (M = {longitud_dft})"
    )
    eje.plot(
        originales, amp_original, "o", markerfacecolor="none", markersize=8,
        color="C1", label=f"Bins originales (M = {x.size})",
    )
    _marcar_tonos_cercanos(eje)
    eje.set(
        title="Espectro de 50 y 52 Hz con 0,25 s de señal",
        xlabel="Frecuencia (Hz)", ylabel="Amplitud lineal",
    )
    eje.legend()
    return _guardar_resultados(salida, "t2_zero_padding", filas, figura)


def _amplitud_db(amplitudes):
    """Convierte a dB relativos a amplitud unitaria con un piso de −160 dB."""
    return 20 * np.log10(np.maximum(amplitudes, _PISO_AMPLITUD))


def experimento_fuga(salida: Path) -> list[Path]:
    """Compara rectangular y Hann a 250 y 2000 puntos y grafica la rejilla densa."""
    t, fuerte = muestrear(lambda t: np.cos(2 * np.pi * 50 * t), _FS, 0.25)
    mezcla = fuerte + 0.001 * np.cos(2 * np.pi * 80 * t)
    figura = Figure(figsize=(9, 7), layout="constrained")
    rejilla = figura.add_gridspec(2, 2)
    general = figura.add_subplot(rejilla[0, :])
    ampliacion_rect = figura.add_subplot(rejilla[1, 0])
    ampliacion_hann = figura.add_subplot(rejilla[1, 1], sharey=ampliacion_rect)
    ampliacion_hann.tick_params(labelleft=False)

    filas = []
    n = fuerte.size
    for ventana, eje, nombre, color in (
        ("rect", ampliacion_rect, "Rectangular", "C0"),
        ("hann", ampliacion_hann, "Hann", "C1"),
    ):
        for nfft in (n, 8 * n):
            freqs, amp_mezcla = espectro(mezcla, _FS, ventana=ventana, nfft=nfft)
            _, amp_fuerte = espectro(fuerte, _FS, ventana=ventana, nfft=nfft)
            mezcla_db, fuerte_db = _amplitud_db(amp_mezcla), _amplitud_db(amp_fuerte)
            bin_debil = np.argmin(np.abs(freqs - 80))
            filas.append(
                dict(
                    ventana=ventana, fs_hz=_FS, duracion_s=n / _FS, muestras_originales=n,
                    nfft=nfft, separacion_bins_hz=_FS / nfft,
                    frecuencia_bin_hz=freqs[bin_debil],
                    mezcla_db=mezcla_db[bin_debil], solo_fuerte_db=fuerte_db[bin_debil],
                    cambio_al_agregar_tono_db=mezcla_db[bin_debil] - fuerte_db[bin_debil],
                    tono_debil_nominal_db=_amplitud_db(0.001),
                    maximo_local_mezcla=bin_debil in _maximos_locales(amp_mezcla),
                    maximo_local_solo_fuerte=bin_debil in _maximos_locales(amp_fuerte),
                )
            )

        general.plot(freqs, mezcla_db, color=color, label=nombre)
        eje.plot(freqs, mezcla_db, color=color, label="Ambos tonos")
        eje.plot(freqs, fuerte_db, "--", color="0.35", label="Solo tono de 50 Hz")
        eje.axvline(80, color="0.4", linestyle=":", linewidth=1)
        eje.set(title=nombre, xlabel="Frecuencia (Hz)", xlim=(72, 88), ylim=(-90, -18))
        eje.grid(alpha=0.25)
        eje.legend(loc="lower left")

    for frecuencia in (50, 80):
        general.axvline(frecuencia, color="0.4", linestyle=":", linewidth=1)
    general.set(
        title="Fuga de 50 Hz en la región del tono débil de 80 Hz",
        xlabel="Frecuencia (Hz)", ylabel="Amplitud (dB ref. 1)", xlim=(32, 100), ylim=(-110, 5),
    )
    general.grid(alpha=0.25)
    general.legend()
    ampliacion_rect.set_ylabel("Amplitud (dB ref. 1)")
    return _guardar_resultados(salida, "t2_fuga_ventanas", filas, figura)


def ejecutar(salida: Path) -> list[Path]:
    """Genera y devuelve los archivos de los cuatro experimentos."""
    return [
        *experimento_benchmark(salida),
        *experimento_resolucion(salida),
        *experimento_zero_padding(salida),
        *experimento_fuga(salida),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--salida", type=Path, default=Path("out"), help="directorio de salida"
    )
    argumentos = parser.parse_args()
    for ruta in ejecutar(argumentos.salida):
        print(ruta)


if __name__ == "__main__":
    main()
