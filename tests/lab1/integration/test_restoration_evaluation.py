import csv

import numpy as np
from PIL import Image

from psi_lab.lab1.restoration_evaluation import benchmark_restorations, evaluate_real_photo
from psi_lab.lab1.ruido_periodico import interferencia_periodica


def test_reference_benchmark_meets_the_team_threshold():
    size = 128
    y, x = np.mgrid[:size, :size]
    reference = 0.5 + 0.2 * np.cos(2 * np.pi * x / size) * np.cos(2 * np.pi * y / size)
    rows = benchmark_restorations(reference, [(0.15, 19 / size, 13 / size)])
    scores = {label: (db, similarity) for label, db, similarity in rows}
    assert set(scores) == {"Input", "Ideal notch", "Gaussian notch", "Gaussian low-pass"}
    for method in ("Ideal notch", "Gaussian notch"):
        db, similarity = scores[method]
        assert db > 40 and db > scores["Input"][0] + 20
        assert similarity > scores["Input"][1]


def test_no_reference_outputs_use_only_the_observed_image(tmp_path):
    # La prueba de integración genera las franjas localmente y no descarga fotografías.
    reference = np.full((127, 128), 0.5)
    observed, _ = interferencia_periodica(reference, [(0.15, 19.2 / 128, 13.2 / 127)])
    table = tmp_path / "energy.csv"
    figure = tmp_path / "restoration.png"
    evaluate_real_photo(observed, figure, table)
    with table.open(encoding="utf-8") as stream:
        (row,) = csv.DictReader(stream)
    assert int(row["peak_pairs"]) == 1
    assert float(row["local_energy_change_db"]) < -6
    with Image.open(figure) as image:
        image.verify()
