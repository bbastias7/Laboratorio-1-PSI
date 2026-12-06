import csv

import pytest
from PIL import Image

from psi_lab.lab1.experimentos_muestreo import ejecutar, figura_aliasing, tabla_aliasing


def test_tabla_aliasing_compara_los_cuatro_picos_con_la_prediccion(tmp_path):
    ruta = tmp_path / "tablas" / "aliasing.csv"

    assert tabla_aliasing(ruta) == ruta

    with ruta.open(newline="", encoding="utf-8") as archivo:
        lector = csv.reader(archivo)
        assert next(lector) == [
            "frecuencia_original_hz",
            "frecuencia_muestreo_hz",
            "frecuencia_aparente_teorica_hz",
            "frecuencia_aparente_medida_hz",
            "error_absoluto_hz",
        ]
        filas = [[float(valor) for valor in fila] for fila in lector]

    assert [fila[0] for fila in filas] == [3, 7, 13, 23]
    for _, fs, teorica, medida, error in filas:
        assert fs == 10
        assert teorica == 3
        assert medida == pytest.approx(teorica, rel=0, abs=1e-12)
        assert error == abs(medida - teorica)


def test_figura_aliasing_genera_un_png_con_muestras_coincidentes(tmp_path):
    ruta = tmp_path / "figuras" / "aliasing.png"

    diferencia_maxima = figura_aliasing(ruta)

    assert diferencia_maxima == pytest.approx(0, abs=1e-12)
    with Image.open(ruta) as figura:
        assert figura.format == "PNG"
        figura.verify()


def test_ejecutar_escribe_ambos_artefactos_en_el_directorio_indicado(tmp_path):
    salida = tmp_path / "resultados"
    esperados = {salida / "t1_aliasing.csv", salida / "t1_aliasing.png"}

    assert set(ejecutar(salida)) == esperados
    assert set(salida.iterdir()) == esperados
    assert all(ruta.stat().st_size > 0 for ruta in esperados)
