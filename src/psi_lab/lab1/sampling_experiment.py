"""Compare direct and antialiased spatial decimation for C5."""

import argparse
from pathlib import Path

from matplotlib.figure import Figure

from .datos import load_periodic_photo, load_sampling_photo
from .spatial import downsample, downsample_antialiased, zone_plate


def save_sampling_figure(image, title, output_path):
    """Save the original and paired reductions on a shared grayscale scale."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure = Figure(figsize=(10, 6.8), layout="constrained")
    figure.suptitle(title)
    grid = figure.add_gridspec(2, 3)

    def show(axis, pixels, label):
        # Fijar la escala y desactivar el suavizado permite comparar ambas reducciones.
        axis.imshow(pixels, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        height, width = pixels.shape
        axis.set_title(f"{label}\n{width} × {height} px", fontsize=10)
        axis.set_axis_off()

    show(figure.add_subplot(grid[:, 0]), image, "Original")
    for row, factor in enumerate((2, 4)):
        show(figure.add_subplot(grid[row, 1]), downsample(image, factor), f"Direct · ÷{factor}")
        reduced = downsample_antialiased(image, factor)
        show(figure.add_subplot(grid[row, 2]), reduced, f"FIR then decimate · ÷{factor}")
    figure.savefig(output_path, dpi=180)


def run_sampling_experiment(output_dir):
    """Generate both C5 comparisons and return their paths."""
    output_dir = Path(output_dir)
    plate_path = output_dir / "zone_plate.png"
    photo_path = output_dir / "camera.png"
    save_sampling_figure(zone_plate(256), "Zone plate", plate_path)
    save_sampling_figure(load_sampling_photo(), "Camera", photo_path)
    return [plate_path, photo_path]


# El ejecutor común busca este nombre en cada módulo registrado.
ejecutar = run_sampling_experiment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("out"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    run_sampling_experiment(args.output_dir)
    photo = load_periodic_photo(args.data_dir)
    print(f"C4 periodic photograph ready: {photo.shape[1]} × {photo.shape[0]} pixels.")
    print(f"C5 sampling figures saved to {args.output_dir}.")


if __name__ == "__main__":
    main()
