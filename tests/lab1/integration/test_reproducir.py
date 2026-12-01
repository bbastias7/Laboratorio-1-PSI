from psi_lab.lab1 import experimentos_convolucion_filtros as experimentos
from psi_lab.lab1 import reproducir

ESPERADOS = [
    "t3_lineal_vs_circular.png",
    "t3_tiempos.png",
    "t3_tiempos.csv",
    "t3_cruce.md",
    "t4_tipos.png",
    "t4_ventanas.png",
    "t4_tabla.md",
    "t4_tabla.csv",
    "t4_chirp.png",
]


def test_experimentos_generan_los_archivos_esperados(tmp_path):
    salida = tmp_path / "resultados"
    generados = experimentos.ejecutar(salida, rapido=True)
    for nombre in ESPERADOS:
        assert (salida / nombre).stat().st_size > 0, nombre
    assert {p.name for p in generados} == set(ESPERADOS)


def test_reproducir_propaga_fallos(tmp_path, monkeypatch):
    monkeypatch.setattr(reproducir, "EXPERIMENTOS", ["modulo.que.no.existe"])
    try:
        reproducir.main(["--salida", str(tmp_path)])
    except ModuleNotFoundError:
        return
    raise AssertionError("el fallo del experimento debe propagarse")
