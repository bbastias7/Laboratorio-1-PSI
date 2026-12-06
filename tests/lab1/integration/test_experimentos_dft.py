import csv
from functools import partial

import numpy as np
import pytest
from PIL import Image

from psi_lab.lab1 import experimentos_dft as experimentos


def _leer_tabla(ruta):
    with ruta.open(newline="", encoding="utf-8") as archivo:
        return list(csv.DictReader(archivo))


@pytest.fixture(scope="module")
def salida_dft(tmp_path_factory):
    salida = tmp_path_factory.mktemp("experimentos_dft") / "resultados"
    benchmark_reducido = partial(
        experimentos.experimento_benchmark, tamanos=(16, 32, 64), lotes=3
    )
    with pytest.MonkeyPatch.context() as cambios:
        cambios.setattr(experimentos, "experimento_benchmark", benchmark_reducido)
        archivos = experimentos.ejecutar(salida)
    return salida, archivos


def test_ejecutar_genera_csv_y_png_en_el_directorio_indicado(salida_dft):
    salida, archivos = salida_dft
    nombres = ("t2_benchmark_dft_fft", "t2_resolucion", "t2_zero_padding", "t2_fuga_ventanas")
    esperados = {salida / f"{nombre}.{ext}" for nombre in nombres for ext in ("csv", "png")}
    esperados.add(salida / "t2_benchmark_pendientes.csv")

    assert set(archivos) == set(salida.iterdir()) == esperados
    for ruta in archivos:
        if ruta.suffix == ".png":
            with Image.open(ruta) as figura:
                assert figura.format == "PNG"
                assert figura.info["dpi"] == pytest.approx((300, 300), abs=0.01)
                figura.verify()
        else:
            assert _leer_tabla(ruta)


def test_benchmark_mide_tiempos_y_ajustes_validos_con_tamanos_reducidos(salida_dft):
    salida, _ = salida_dft
    filas = _leer_tabla(salida / "t2_benchmark_dft_fft.csv")
    ajustes = _leer_tabla(salida / "t2_benchmark_pendientes.csv")

    assert [int(fila["muestras"]) for fila in filas] == [16, 32, 64]
    for fila in filas:
        for algoritmo in ("dft", "fft"):
            q1 = float(fila[f"{algoritmo}_q1_s"])
            mediana = float(fila[f"{algoritmo}_s"])
            q3 = float(fila[f"{algoritmo}_q3_s"])
            assert 0 < q1 <= mediana <= q3 < np.inf
            repeticiones = int(fila[f"repeticiones_{algoritmo}"])
            assert repeticiones >= 3 and repeticiones % 3 == 0
        cociente = float(fila["dft_s"]) / float(fila["fft_s"])
        assert float(fila["aceleracion"]) == pytest.approx(cociente)
    assert [fila["algoritmo"] for fila in ajustes] == ["dft", "fft"]
    for fila in ajustes:
        assert np.isfinite(float(fila["pendiente_medida"]))
        assert np.isfinite(float(fila["pendiente_referencia"]))


def test_resolucion_registra_los_bins_y_exige_un_valle_entre_picos(salida_dft):
    salida, _ = salida_dft
    filas = _leer_tabla(salida / "t2_resolucion.csv")

    assert [float(fila["duracion_s"]) for fila in filas] == [0.25, 0.5, 1, 2]
    assert [int(fila["muestras_originales"]) for fila in filas] == [250, 500, 1000, 2000]
    assert [float(fila["separacion_bins_hz"]) for fila in filas] == [4, 2, 1, 0.5]
    for fila in filas:
        assert fila["muestras_originales"] == fila["nfft"]
        assert fila["separacion_bins_hz"] == fila["inversa_duracion_hz"]
    assert filas[1]["bins_destacados_hz"] == "50;52"
    assert [fila["picos_hz"] for fila in filas] == ["52", "", "50;52", "50;52"]
    assert [fila["dos_picos_distinguibles"] for fila in filas] == ["False", "False", "True", "True"]


def test_zero_padding_entrega_las_mismas_muestras_y_conserva_los_bins_originales(
    tmp_path, monkeypatch
):
    espectro = experimentos.espectro
    llamadas = []

    def registrar(x, fs, ventana, nfft):
        freqs, amp = espectro(x, fs, ventana, nfft)
        llamadas.append((x, fs, ventana, nfft, freqs, amp))
        return freqs, amp

    monkeypatch.setattr(experimentos, "espectro", registrar)
    csv_generado, _ = experimentos.experimento_zero_padding(tmp_path)

    original, rellena = llamadas
    assert original[0] is rellena[0]
    t = np.arange(250) / 1000
    esperada = np.cos(2 * np.pi * 50 * t) + np.cos(2 * np.pi * 52 * t)
    np.testing.assert_array_equal(original[0], esperada)
    assert original[1:4] == (1000, "rect", 250)
    assert rellena[1:4] == (1000, "rect", 2000)
    assert original[4].shape == original[5].shape == (126,)
    assert rellena[4].shape == rellena[5].shape == (1001,)
    np.testing.assert_allclose(original[4], rellena[4][::8], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(original[5], rellena[5][::8], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.diff(rellena[4]), 0.5, rtol=0, atol=1e-12)
    filas = _leer_tabla(csv_generado)
    assert [(fila["ceros_agregados"], fila["picos_hz"]) for fila in filas] == [
        ("0", "52"), ("1750", "51")
    ]


def test_fuga_compara_ambas_ventanas_con_la_referencia_del_tono_fuerte(salida_dft):
    salida, _ = salida_dft
    filas = _leer_tabla(salida / "t2_fuga_ventanas.csv")
    assert all(float(fila["frecuencia_bin_hz"]) == 80 for fila in filas)
    assert all(float(fila["tono_debil_nominal_db"]) == -60 for fila in filas)
    for longitud in (250, 2000):
        rectangular, hann = [fila for fila in filas if int(fila["nfft"]) == longitud]
        assert (rectangular["ventana"], hann["ventana"]) == ("rect", "hann")
        for campo in ("duracion_s", "fs_hz", "muestras_originales", "separacion_bins_hz"):
            assert rectangular[campo] == hann[campo]
        assert float(hann["solo_fuerte_db"]) < -60 < float(rectangular["solo_fuerte_db"])
        aumento_hann = float(hann["cambio_al_agregar_tono_db"])
        aumento_rectangular = float(rectangular["cambio_al_agregar_tono_db"])
        assert aumento_hann > aumento_rectangular
    assert filas[-1]["maximo_local_mezcla"] == filas[-1]["maximo_local_solo_fuerte"] == "True"
