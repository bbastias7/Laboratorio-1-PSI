"""Reproduce las figuras y tablas del Laboratorio 1.

Uso: python -m psi_lab.lab1.reproducir [--salida out]
"""

import argparse
import importlib
from pathlib import Path

# Cada integrante agrega aquí su módulo de experimentos. Cada módulo debe
# exponer ejecutar(salida: Path), que escribe sus resultados en ese directorio.
# Los fallos se propagan: un experimento que falla hace fallar el comando.
EXPERIMENTOS = [
    "psi_lab.lab1.experimentos_muestreo",
    "psi_lab.lab1.experimentos_dft",
    "psi_lab.lab1.experimentos_convolucion_filtros",
    "psi_lab.lab1.experimentos_espectral",
    "psi_lab.lab1.sampling_experiment",
    "psi_lab.lab1.restoration_evaluation",
]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--salida", default="out", help="directorio de salida (por defecto: out)")
    argumentos = parser.parse_args(argv)
    salida = Path(argumentos.salida)

    for nombre in EXPERIMENTOS:
        print(f"[reproducir] {nombre}", flush=True)
        modulo = importlib.import_module(nombre)
        archivos = modulo.ejecutar(salida)
        for ruta in archivos or []:
            print(f"  {ruta}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
