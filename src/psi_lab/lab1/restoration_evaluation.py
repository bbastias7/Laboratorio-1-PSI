"""Full-reference benchmarks (C3) and evaluation of real periodic noise (C4)."""

import csv
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from .pasabajos_espacial import pasabajos_gaussiano

from .analisis_espectral import espectro_2d, magnitud_log
from .datos import load_periodic_photo, load_sampling_photo
from .metrics import psnr, ssim
from .notch import aplicar_mascara, detectar_picos, mascara_notch
from .ruido_periodico import interferencia_periodica


def benchmark_restorations(reference, components):
    """Compare four methods against one clean grayscale reference in [0, 1]."""
    noisy, _ = interferencia_periodica(reference, components)
    peaks = detectar_picos(noisy)
    # Ambos notch reciben los mismos picos. Las métricas usan los valores sin recortar.
    images = {"Input": noisy}
    for label, kind, radius in (("Ideal notch", "ideal", 3), ("Gaussian notch", "gaussiano", 2)):
        mask = mascara_notch(noisy.shape, peaks, radius, kind)
        images[label] = aplicar_mascara(noisy, mask)
    images["Gaussian low-pass"] = pasabajos_gaussiano(noisy, 2)
    return [(label, psnr(reference, image), ssim(reference, image)) for label, image in images.items()]


def save_benchmark_table(path):
    reference = load_sampling_photo()
    height, width = reference.shape
    # Desplazar una fracción de bin reparte la energía fuera de los máximos.
    cases = {
        "On-bin": [(0.15, 60 / width, 40 / height), (0.10, -30 / width, 90 / height)],
        "Off-bin": [(0.15, 60.4 / width, 40.3 / height), (0.10, -30.5 / width, 90.2 / height)],
    }
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("condition", "method", "psnr_db", "ssim"))
        for case, components in cases.items():
            for method, score, similarity in benchmark_restorations(reference, components):
                writer.writerow((case, method, f"{score:.4f}", f"{similarity:.6f}"))


def evaluate_real_photo(photo, figure_path, table_path):
    """Save paired spatial/spectral views and local spectral energy measurements."""
    # El espectro presenta picos secundarios por encima de 2.5 sobre el fondo local.
    peaks = detectar_picos(photo, umbral=2.5)
    if not peaks:
        raise ValueError("No periodic peaks detected in the real photograph")
    sigma = 2
    mask = mascara_notch(photo.shape, peaks, sigma, "gaussiano")
    filtered = aplicar_mascara(photo, mask)
    before, after = espectro_2d(photo), espectro_2d(filtered)

    # Medimos energía en discos y no en el bin central que el notch anula por diseño.
    neighborhoods = mascara_notch(photo.shape, peaks, 2 * sigma, "ideal") == 0
    before_energy = np.sum(abs(before[neighborhoods]) ** 2)
    after_energy = np.sum(abs(after[neighborhoods]) ** 2)
    change_db = 10 * np.log10(after_energy / before_energy)
    with table_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("peak_pairs", "sigma_bins", "measurement_radius_bins", "local_energy_change_db"))
        writer.writerow((len(peaks), sigma, 2 * sigma, f"{change_db:.3f}"))

    figure = Figure(figsize=(10, 6.5), layout="constrained")
    axes = figure.subplots(2, 3)
    height, width = photo.shape
    # El mismo recorte abarca la trama de la mejilla y el borde de la nariz.
    crop = np.s_[height // 2 : 3 * height // 4, width // 2 : 3 * width // 4]
    log_before = magnitud_log(before)
    upper = np.percentile(log_before, 99.9)
    for row, (image, spectrum, label) in enumerate(((photo, log_before, "Input"),
                                                    (filtered, magnitud_log(after), "Filtered"))):
        for axis, values, title, limit in zip(
            axes[row], (image, image[crop], spectrum),
            (label, "Same crop", "Centered log spectrum"), (1, 1, upper),
        ):
            axis.imshow(values, cmap="gray", vmin=0, vmax=limit, interpolation="nearest")
            axis.set_title(title)
            axis.set_axis_off()
    figure.savefig(figure_path, dpi=160)


def run_restoration_evaluation(output_dir):
    """Reproduce the C3 metrics table and both real-photo outputs."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    benchmark = output_dir / "c3_restoration_metrics.csv"
    figure = output_dir / "c4_real_restoration.png"
    measurements = output_dir / "c4_spectral_energy.csv"
    save_benchmark_table(benchmark)
    evaluate_real_photo(load_periodic_photo(), figure, measurements)
    return [benchmark, figure, measurements]


# Interfaz común utilizada por el servicio lab1 de Docker Compose.
ejecutar = run_restoration_evaluation
