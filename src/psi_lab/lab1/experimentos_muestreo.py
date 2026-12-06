"""Genera la tabla y la figura de aliasing de la Tarea 1."""

import argparse
import csv
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from psi_lab.lab1.dft import espectro
from psi_lab.lab1.muestreo import frecuencia_alias, muestrear

_FS = 10
_DURACION = 1


def _coseno(frecuencia):
    return lambda t: np.cos(2 * np.pi * frecuencia * t)


def tabla_aliasing(ruta: Path) -> Path:
    """Escribe las frecuencias teóricas y medidas en Hz y devuelve la ruta."""
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    with ruta.open("w", newline="", encoding="utf-8") as archivo:
        escritor = csv.writer(archivo)
        escritor.writerow(
            [
                "frecuencia_original_hz",
                "frecuencia_muestreo_hz",
                "frecuencia_aparente_teorica_hz",
                "frecuencia_aparente_medida_hz",
                "error_absoluto_hz",
            ]
        )
        for frecuencia in (3, 7, 13, 23):
            _, x = muestrear(_coseno(frecuencia), _FS, _DURACION)
            freqs, amp = espectro(x, _FS, ventana="rect", nfft=None)
            medida = float(freqs[np.argmax(amp)])
            teorica = float(frecuencia_alias(frecuencia, _FS))
            escritor.writerow([frecuencia, _FS, teorica, medida, abs(medida - teorica)])
    return ruta


def figura_aliasing(ruta: Path) -> float:
    """Guarda el PNG y devuelve la diferencia absoluta máxima entre las muestras."""
    coseno_3, coseno_7 = _coseno(3), _coseno(7)
    t, x_3 = muestrear(coseno_3, _FS, _DURACION)
    _, x_7 = muestrear(coseno_7, _FS, _DURACION)
    diferencia_maxima = float(np.max(np.abs(x_3 - x_7)))
    # Las muestras son iguales por periodicidad y paridad del coseno.
    # La tolerancia absoluta cubre el redondeo al evaluar fases distintas.
    if diferencia_maxima > 1e-12:
        raise ValueError(
            f"las muestras no coinciden: diferencia máxima {diferencia_maxima:g}"
        )

    t_denso = np.linspace(0, _DURACION, 1001)
    figura = Figure(figsize=(8, 4), layout="constrained")
    eje = figura.subplots()
    eje.plot(t_denso, coseno_3(t_denso), color="C0", label="Coseno de 3 Hz")
    eje.plot(t_denso, coseno_7(t_denso), "--", color="C1", label="Coseno de 7 Hz")
    eje.vlines(t, 0, x_3, color="0.4", linewidth=1)
    eje.scatter(t, x_3, color="black", s=24, zorder=3, label="Muestras coincidentes")
    eje.set_xticks(t)
    eje.set(xlabel="Tiempo (s)", ylabel="Amplitud (adimensional)")
    eje.grid(axis="x", alpha=0.3)
    eje.legend(loc="lower center", ncols=3, bbox_to_anchor=(0.5, 1.0))
    figura.suptitle("Aliasing de dos cosenos muestreados a 10 Hz")

    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    figura.savefig(ruta, dpi=300, format="png")
    return diferencia_maxima


def ejecutar(salida: Path) -> list[Path]:
    """Genera ambos artefactos en salida y devuelve sus rutas."""
    salida = Path(salida)
    tabla = tabla_aliasing(salida / "t1_aliasing.csv")
    figura = salida / "t1_aliasing.png"
    figura_aliasing(figura)
    return [tabla, figura]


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
