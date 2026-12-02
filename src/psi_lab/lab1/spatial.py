"""Spatial sampling and separable filtering for grayscale images."""

from operator import index

import numpy as np

from .filtros import filtrar, fir_pasabajos


def zone_plate(size):
    """Generate a centered square zone plate with intensities in [0, 1]."""
    size = index(size)
    if size < 1:
        raise ValueError("size must be positive")
    # El origen cae en un píxel para que la fase central sea cero incluso con tamaño par.
    coordinates = np.arange(size, dtype=float) - size // 2
    radius_squared = coordinates[:, None] ** 2 + coordinates[None, :] ** 2
    return 0.5 * (1 + np.cos(np.pi * radius_squared / size))


def downsample(image, factor):
    """Keep every factor-th row and column, starting at pixel (0, 0)."""
    image = np.asarray(image)
    factor = index(factor)
    if image.ndim != 2 or image.size == 0:
        raise ValueError("expected a nonempty grayscale image")
    if factor < 1:
        raise ValueError("factor must be positive")
    return image[::factor, ::factor]


def separable_fir(image, kernel):
    """Convolve rows then columns with a centered odd-length 1D FIR kernel."""
    image = np.asarray(image, dtype=float)
    kernel = np.asarray(kernel, dtype=float)
    if image.ndim != 2 or image.size == 0:
        raise ValueError("expected a nonempty grayscale image")
    if kernel.ndim != 1 or kernel.size % 2 != 1:
        raise ValueError("expected a one-dimensional odd-length kernel")

    # Reflejar los bordes evita introducir un marco oscuro en una imagen constante.
    # La convolución válida elimina ese margen y conserva el tamaño y el centro.
    radius = kernel.size // 2

    def filter_line(line):
        padded = np.pad(line, radius, mode="reflect")
        filtered = filtrar(padded, kernel)
        # filtrar ya compensa el retardo. Solo retiramos el margen reflejado.
        return filtered[radius : radius + line.size]

    filtered_rows = np.apply_along_axis(filter_line, axis=1, arr=image)
    return np.apply_along_axis(filter_line, axis=0, arr=filtered_rows)


def antialias_kernel(factor):
    """Design a 1D Hamming FIR for integer decimation by a factor of at least 2."""
    factor = index(factor)
    if factor < 2:
        raise ValueError("the decimation factor must be at least 2")
    # Con fs=1, las frecuencias se expresan en ciclos por píxel original.
    # Reservamos un margen de transición antes del nuevo Nyquist (0.5/factor).
    cutoff = 0.4 / factor
    # Al duplicar el factor se estrecha la transición y se duplica el orden.
    taps = 20 * factor + 1
    return fir_pasabajos(cutoff, 1.0, taps, "hamming")


def downsample_antialiased(image, factor):
    """Low-pass both axes before keeping the same pixel grid as downsample."""
    kernel = antialias_kernel(factor)
    filtered = separable_fir(image, kernel)
    return downsample(filtered, factor)
