from pathlib import Path

from psi_lab.lab1.experimentos_espectral import ejecutar


def test_ejecutar_genera_todas_las_figuras(tmp_path):
    archivos = ejecutar(tmp_path, rapido=True)
    assert len(archivos) > 0
    for archivo in archivos:
        assert Path(archivo).exists() and Path(archivo).stat().st_size > 0