from functools import partial

from psi_lab.lab1 import experimentos_convolucion_filtros, experimentos_dft, reproducir
from psi_lab.lab1 import (
    experimentos_convolucion_filtros,
    experimentos_dft,
    experimentos_espectral,
    reproducir,
)

ESPERADOS = [
    "t1_aliasing.csv",
    "t1_aliasing.png",
    "t2_benchmark_dft_fft.csv",
    "t2_benchmark_dft_fft.png",
    "t2_benchmark_pendientes.csv",
    "t2_resolucion.csv",
    "t2_resolucion.png",
    "t2_zero_padding.csv",
    "t2_zero_padding.png",
    "t2_fuga_ventanas.csv",
    "t2_fuga_ventanas.png",
    "t3_lineal_vs_circular.png",
    "t3_tiempos.png",
    "t3_tiempos.csv",
    "t3_cruce.md",
    "t4_tipos.png",
    "t4_ventanas.png",
    "t4_tabla.md",
    "t4_tabla.csv",
    "t4_chirp.png",
    "fig_intercambio_fase.png",
    "fig_ruido_periodico.png",
    "fig_picos_detectados.png",
    "fig_notch_vs_pasabajos.png",
    "fig_barrido_radio.png",
    "fig_barrido_umbral.png",
    "fig_limitaciones.png",
    "zone_plate.png",
    "camera.png",
    "c3_restoration_metrics.csv",
    "c4_real_restoration.png",
    "c4_spectral_energy.csv",
]


def test_reproducir_genera_los_archivos_sin_colisiones(tmp_path, monkeypatch, capsys):
    salida = tmp_path / "resultados"
    monkeypatch.setattr(
        experimentos_convolucion_filtros,
        "ejecutar",
        partial(experimentos_convolucion_filtros.ejecutar, rapido=True),
    )
    monkeypatch.setattr(
        experimentos_dft,
        "experimento_benchmark",
        partial(experimentos_dft.experimento_benchmark, tamanos=(16, 32, 64), lotes=3),
    )
    monkeypatch.setattr(
        experimentos_espectral,
        "ejecutar",
        partial(experimentos_espectral.ejecutar, rapido=True),
    )

    assert reproducir.main(["--salida", str(salida)]) == 0

    esperados = {salida / nombre for nombre in ESPERADOS}
    anunciados = [
        linea.strip()
        for linea in capsys.readouterr().out.splitlines()
        if linea.startswith("  ")
    ]
    assert sorted(anunciados) == sorted(str(ruta) for ruta in esperados)
    assert set(salida.iterdir()) == esperados
    for ruta in esperados:
        assert ruta.stat().st_size > 0, ruta


def test_reproducir_propaga_fallos(tmp_path, monkeypatch):
    monkeypatch.setattr(reproducir, "EXPERIMENTOS", ["modulo.que.no.existe"])
    try:
        reproducir.main(["--salida", str(tmp_path)])
    except ModuleNotFoundError:
        return
    raise AssertionError("el fallo del experimento debe propagarse")
