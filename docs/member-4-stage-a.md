# Member 4 · Image metrics and spatial sampling

Stage A delivers the full-reference metrics for C3, the input photograph for C4,
and the unfiltered sampling baseline for C5. Stage B adds antialiasing to C5.
The public functions take 2D
grayscale arrays in row, column order. The loaders return floats in [0, 1].

## Run locally

From the repository root, use Python 3.11 or newer. In PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[test]"
.\.venv\Scripts\python.exe -m pytest -q tests/lab1
.\.venv\Scripts\python.exe -m psi_lab.lab1.sampling_experiment
```

The test suite uses synthetic inputs. The experiment writes
`out/zone_plate.png` and `out/camera.png`, each showing the original and the
factor-2 and factor-4 reductions with and without the FIR. Both figures also
run through `docker compose run --rm lab1`. The standalone command additionally downloads the C4 image to
`data/period_input.jpg`. Subsequent runs reuse that file after checking its
SHA-256 digest. Data and plots are excluded from Git.

## Interfaces

| Module in `psi_lab.lab1` | Function | Result |
| --- | --- | --- |
| `metrics` | `psnr(reference, image, data_range=1.0)` | PSNR in dB for equally sized images. An exact match returns positive infinity. |
| `metrics` | `ssim(reference, image, data_range=1.0)` | Mean scikit-image SSIM, using a 7 × 7 window. Both dimensions must be at least 7. |
| `spatial` | `zone_plate(size)` | A square zone plate with the origin at pixel `(size // 2, size // 2)`. |
| `spatial` | `downsample(image, factor)` | Every factor-th row and column from pixel (0, 0). Each output dimension rounds up. |
| `spatial` | `separable_fir(image, kernel)` | Floating-point image of the original shape. The same odd-length 1D kernel is convolved along rows and columns with reflected borders. |
| `spatial` | `antialias_kernel(factor)` | Unit-gain Hamming FIR for integer factors ≥ 2. Frequencies use cycles per original pixel. |
| `spatial` | `downsample_antialiased(image, factor)` | Low-pass both axes and sample the same grid as `downsample`. |
| `datos` | `load_sampling_photo()` | The bundled scikit-image camera photograph for C5. |
| `datos` | `load_periodic_photo(data_dir="data")` | The OpenCV photograph with periodic interference for C4, with no clean reference. |

For C3, compare every restoration against the same clean image at the same
resolution. Use a fixed nominal intensity range throughout, e.g. 1 for
normalized floats or 255 for 8-bit images. For C4, assess the real pattern
and the preservation of detail visually and in the spectrum.

## C5 results and filter design

The zone plate's horizontal and vertical frequency components grow with
distance from the center. Direct decimation folds components above the new
Nyquist limit into lower frequencies, producing extra rings. The per-axis limit
is 0.25 cycles per original pixel for factor 2 and 0.125 for factor 4.

With one input sample per pixel, we use a Hamming window and a cutoff at
80% of the new Nyquist limit. An odd tap count centers the kernel on a pixel.
Doubling the filter order for factor 4 narrows the transition band to match the
smaller frequency budget. The table gives the largest per-axis response from
the new Nyquist frequency through 0.5 cycles per pixel, measured with
`respuesta_frecuencia(kernel, 1.0, n=8193)` on a uniform frequency grid.

| Factor | Cutoff (cycles/pixel) | New Nyquist (cycles/pixel) | Taps | Peak stopband gain |
| --- | --- | --- | --- | --- |
| 2 | 0.200 | 0.250 | 41 | −53.6 dB |
| 4 | 0.100 | 0.125 | 81 | −52.6 dB |

For the zone plate, the local frequency components are x/M and y/M.
At factor 4 the representable region is smaller, so false rings appear
closer to the center in the direct reduction. The FIR suppresses the outer
fringes toward their mean gray level and preserves the slower central rings.
On the camera image the trade-off is visible in the factor-4 panels: the
diagonal tripod legs look jagged and the grass looks grainy after direct
decimation. Prefiltering smooths the legs and removes fine grass texture.
It cannot recover detail above the new
Nyquist limit. Each pair shows the same field of view and grayscale range.

The integrated C3/C4 evaluation and C5 findings are documented in the
[report section](../informe/seccion-integrante-4.md).

The C4 image comes from the OpenCV 4.5.5 tutorial. The download URL is pinned
in `datos.py`. [OpenCV, Periodic Noise Removing Filter](https://docs.opencv.org/4.5.5/d2/d0b/tutorial_periodic_noise_removing_filter.html)
