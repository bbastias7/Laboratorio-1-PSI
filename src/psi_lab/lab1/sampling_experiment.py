"""Generate the unfiltered C5 figures and prepare the C4 input photograph."""

import argparse
from pathlib import Path

from matplotlib.figure import Figure

from .datos import load_periodic_photo, load_sampling_photo
from .spatial import downsample, zone_plate


def save_sampling_figure(image, title, output_path):
    """Save original, factor-2 and factor-4 samples using the same intensity scale."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure = Figure(figsize=(12, 4.4), layout="constrained")
    figure.suptitle(title)
    for axis, factor in zip(figure.subplots(1, 3), (1, 2, 4)):
        sampled = downsample(image, factor)
        # El visor no debe suavizar los anillos que intentamos observar.
        axis.imshow(sampled, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        height, width = sampled.shape
        label = "Original" if factor == 1 else f"Every {factor} pixels"
        axis.set_title(f"{label} ({width} × {height})")
        axis.set_axis_off()
    figure.savefig(output_path, dpi=150)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("out"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    save_sampling_figure(zone_plate(256), "Zone plate", args.output_dir / "zone_plate.png")
    save_sampling_figure(load_sampling_photo(), "Camera", args.output_dir / "camera.png")
    photo = load_periodic_photo(args.data_dir)
    print(f"C4 periodic photograph ready: {photo.shape[1]} × {photo.shape[0]} pixels.")
    print(f"C5 sampling figures saved to {args.output_dir}.")


if __name__ == "__main__":
    main()
