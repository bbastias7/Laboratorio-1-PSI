# Laboratorio 1 · Procesamiento de Señales e Imágenes

Implementación del Laboratorio 1 (opción C, imágenes): muestreo, DFT, convolución, filtros FIR por ventana y un caso aplicado sobre imágenes. La parte común usa únicamente NumPy para el cálculo. `np.fft` y `scipy.signal` se usan como referencia en las pruebas. El benchmark de la Tarea 2.2 también usa `np.fft.fft` como referencia de tiempo.

## Estructura

```
src/psi_lab/lab1/
  muestreo.py                          Tarea 1: muestreo y aliasing
  dft.py                               Tarea 2: DFT/IDFT 1D y 2D por definición
  convolucion.py                       Tarea 3: convolución directa y por FFT radix-2
  filtros.py                           Tarea 4: filtros FIR por ventana
  experimentos_muestreo.py             Figura y tabla de la Tarea 1
  experimentos_dft.py                  Figuras y tablas de la Tarea 2
  experimentos_convolucion_filtros.py  Figuras y tablas de las Tareas 3 y 4
  caso_imagen.py                       Caso aplicado C: punto de entrada público (re-exporta las funciones del caso)
  analisis_espectral.py                C1: espectro 2D, magnitud, fase e intercambio de fase
  ruido_periodico.py                   C2: interferencia periódica sintética y posición de sus picos
  notch.py                             C2: detección automática de picos y filtros notch
  pasabajos_espacial.py                C3: núcleo y pasabajos gaussiano por convolución propia
  metrics.py                           C3: PSNR y SSIM
  restoration_evaluation.py            C3 y C4: benchmark de restauración y fotografía real
  spatial.py                           C5: zone plate, submuestreo y FIR antialiasing separable
  sampling_experiment.py               C5: figuras de muestreo espacial
  datos.py                             Carga de las imágenes (cámara y fotografía periódica)
  experimentos_espectral.py            Figuras del análisis espectral y los filtros notch
  reproducir.py                        Ejecuta todos los experimentos
tests/lab1/unit/                       Pruebas unitarias
tests/lab1/integration/                Pruebas de humo de los experimentos
informe/lab1.pdf                       Informe final (máximo 10 páginas)
Dockerfile, compose.yaml               Entorno reproducible
.github/workflows/ci.yml               Integración continua
```

Los datos (`data/`) y los resultados (`out/`) no se versionan.

## Instalación local

Requiere Python 3.11 o superior.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[test]'
pytest
```

Para generar figuras y tablas:

```bash
python -m psi_lab.lab1.reproducir --salida out
```

El comando llama a `ejecutar(salida: Path)` de cada módulo registrado y muestra las rutas generadas. Puedes seleccionar otro directorio con `--salida`.

| Módulo | Archivos generados |
|---|---|
| `experimentos_muestreo` | `t1_aliasing.csv` y `t1_aliasing.png` |
| `experimentos_dft` | Un CSV y un PNG por experimento (`t2_benchmark_dft_fft`, `t2_resolucion`, `t2_zero_padding` y `t2_fuga_ventanas`), más `t2_benchmark_pendientes.csv` |
| `experimentos_convolucion_filtros` | `t3_lineal_vs_circular.png`, `t3_tiempos.png`, `t3_tiempos.csv`, `t3_cruce.md`, `t4_tipos.png`, `t4_ventanas.png`, `t4_tabla.csv`, `t4_tabla.md` y `t4_chirp.png` |
| `experimentos_espectral` | `fig_intercambio_fase.png`, `fig_ruido_periodico.png`, `fig_picos_detectados.png`, `fig_notch_vs_pasabajos.png`, `fig_barrido_radio.png`, `fig_barrido_umbral.png` y `fig_limitaciones.png` |
| `sampling_experiment` | `zone_plate.png` y `camera.png` |
| `restoration_evaluation` | `c3_restoration_metrics.csv`, `c4_real_restoration.png` y `c4_spectral_energy.csv` (descarga la fotografía en la primera ejecución) |

## Docker

```bash
docker compose run --rm tests   # ejecuta pytest en el contenedor
docker compose run --rm lab1    # genera figuras y tablas en ./out
```

El servicio `lab1` monta `./out` y `./data` dentro del contenedor.

## Flujo de trabajo con git

- Cada integrante trabaja en su propia rama (`integrante-N-descripcion`) a partir de `main`.
- Los cambios se integran a `main` mediante pull request; la integración continua (`pytest` en Python 3.11 y 3.12, y las pruebas dentro de Docker) debe estar en verde.
- Commits convencionales (`feat(...)`, `fix(...)`, `docs(...)`, `ci: ...`).
- La entrega se marca con la etiqueta `lab1` sobre `main`.

## Interfaz

Todas las funciones validan sus entradas: vectores unidimensionales no vacíos, numéricos y finitos (`ValueError` o `TypeError` en caso contrario). Las frecuencias se expresan en Hz y los tiempos en segundos.

### `psi_lab.lab1.muestreo`

| Función | Argumentos | Resultado |
|---|---|---|
| `muestrear(fun, fs, duracion)` | `fun`: función invocable que recibe el arreglo de tiempos; `fs` > 0 (Hz); `duracion` > 0 (s) | `(t, x)`: instantes `n / fs` y valores; longitud `round(fs * duracion)` |
| `frecuencia_alias(f, fs)` | `f`: frecuencia original (Hz); `fs` > 0 (Hz) | frecuencia aparente en `[0, fs / 2]` |

### `psi_lab.lab1.dft`

| Función | Argumentos | Resultado |
|---|---|---|
| `dft(x)` | vector de N muestras | N coeficientes complejos, `k = 0..N-1` |
| `idft(X)` | vector de N coeficientes | N muestras complejas (normalización 1/N) |
| `espectro(x, fs, ventana="rect", nfft=None)` | vector real de N muestras, `fs` > 0 (Hz), ventana `"rect"`, `"hann"` o `"hamming"`, longitud de DFT `nfft` entera ≥ N (por defecto N) | `(freqs, amp)`: vectores de longitud `M // 2 + 1` para una DFT de M puntos, con frecuencias en Hz y amplitudes lineales |
| `dft2d(imagen)` | matriz no vacía | matriz compleja de igual forma, frecuencia cero en `[0, 0]` |
| `idft2d(F)` | matriz de coeficientes | matriz compleja de igual forma |

### `psi_lab.lab1.convolucion`

| Función | Argumentos | Resultado |
|---|---|---|
| `convolucion_directa(x, h)` | `x`: N muestras; `h`: M coeficientes | convolución lineal de longitud `N + M - 1`, por definición, costo O(N·M) |
| `convolucion_fft(x, h, rellenar=True)` | igual; `rellenar` opcional | con `rellenar=True`, la misma convolución lineal mediante el teorema de convolución (relleno con ceros a la potencia de dos >= `N + M - 1`). Con `rellenar=False`, convolución circular de longitud `max(N, M)` (sin relleno), para comparar con la lineal |
| `fft_radix2(x)` | vector de N muestras | DFT por FFT radix-2 propia (potencias de dos); para otras longitudes usa `dft` |
| `ifft_radix2(X)` | vector de N coeficientes | DFT inversa |

El resultado es real si `x` y `h` son reales, y complejo en otro caso.

### `psi_lab.lab1.filtros`

| Función | Argumentos | Resultado |
|---|---|---|
| `ventana(nombre, n)` | `nombre`: `"rect"` (alias `"rectangular"`, `"boxcar"`), `"hamming"`, `"hann"` (alias `"hanning"`) o `"blackman"`, sin distinguir mayúsculas; `n` >= 1 | ventana simétrica de `n` muestras |
| `fir_pasabajos(fc, fs, n_coef, ventana="hamming")` | `0 < fc < fs/2` (Hz); `fs` (Hz); `n_coef` entero >= 1 (se acepta `21.0`) | `n_coef` coeficientes, sinc enventanada con ganancia en continua 1 |
| `fir_pasaaltos(fc, fs, n_coef, ventana="hamming")` | igual; `n_coef` **impar** | inversión espectral del pasabajos |
| `fir_pasabanda(f1, f2, fs, n_coef, ventana="hamming")` | `0 < f1 < f2 < fs/2` | `pasabajos(f2) - pasabajos(f1)` |
| `fir_rechazabanda(f1, f2, fs, n_coef, ventana="hamming")` | igual; `n_coef` **impar** | inversión espectral del pasabanda |
| `respuesta_frecuencia(h, fs, n=4096)` | `h`: coeficientes; `fs` (Hz); `n` >= 2 | `(freqs, H)`: `n` frecuencias de 0 a `fs/2` (Nyquist incluido) y `H` complejo |
| `filtrar(x, h, metodo="auto")` | `x`: señal; `h`: coeficientes; `metodo`: `"auto"`, `"directa"` o `"fft"` | señal de la longitud de `x`, con el retardo `(len(h) - 1) // 2` compensado |

Los filtros pasaaltos y rechazabanda exigen longitud impar porque, con longitud par, la simetría fuerza un cero en Nyquist.

### Caso aplicado C (imágenes)

Punto de entrada: `psi_lab.lab1.caso_imagen`, que re-exporta las funciones de los módulos del caso y agrega el pasabajos gaussiano propio. En el caso se permite `np.fft` y filtros propios. Los únicos usos auxiliares de bibliotecas son `scipy.ndimage` (`maximum_filter` y `median_filter` en la detección de picos) y `skimage.metrics` (SSIM). El pasabajos gaussiano espacial es convolución propia (`convolucion_directa`), sin `scipy.ndimage.gaussian_filter`.

Las imágenes son matrices 2D reales (float), con intensidades nominales en [0, 1]. Las posiciones en el espectro son `(fila, columna)` sobre el espectro **centrado** (`fftshift`); las frecuencias espaciales se dan en ciclos/píxel.

```python
from psi_lab.lab1.caso_imagen import filtro_notch, pasabajos_gaussiano, psnr
```

#### `psi_lab.lab1.caso_imagen`: análisis espectral y filtros notch

| Módulo de origen | Función | Argumentos | Resultado |
|---|---|---|---|
| `analisis_espectral` | `espectro_2d(imagen, propia=False)` | matriz 2D; `propia=True` usa `dft2d` | DFT 2D centrada (compleja), misma forma |
| | `magnitud_log(F)` / `fase(F)` | espectro `F` | `log(1+\|F\|)` / fase en (−π, π], misma forma |
| | `intercambiar_fase(img_a, img_b, propia=False)` | dos matrices del mismo tamaño | `(\|A\| con fase de B, \|B\| con fase de A)`, dos matrices reales |
| `ruido_periodico` | `interferencia_periodica(imagen, componentes)` | `componentes`: lista de `(A, u0, v0)`, con `A` en la unidad de la imagen y `u0`, `v0` en ciclos/píxel | `(imagen_con_ruido, ruido)`, ambas de la forma de `imagen` |
| | `posiciones_pico(forma, u0, v0)` | `forma = (filas, columnas)`; `u0`, `v0` en ciclos/píxel | los dos `(fila, columna)` del espectro centrado |
| `notch` | `detectar_picos(imagen, umbral=1.5, radio_dc=8, vecindad=7, tam_fondo=21, n_max=None, ventana=True)` | matriz 2D; `umbral`: residuo mínimo (log natural) sobre el fondo local; `radio_dc`, `vecindad` y `tam_fondo` en píxeles | lista de `(fila, columna)`, uno por par simétrico, de mayor a menor residuo |
| | `mascara_notch(forma, picos, radio, tipo="gaussiano")` | `radio` en bins (`"ideal"`) o sigma en bins (`"gaussiano"`) | máscara real de `forma` con valores en [0, 1] |
| | `aplicar_mascara(imagen, H)` | imagen y máscara centrada de la misma forma | imagen filtrada real, misma forma |
| | `filtro_notch(imagen, radio=3, tipo="gaussiano", **kwargs)` | `kwargs` se pasan a `detectar_picos` | `(filtrada, picos, H)` |

#### `psi_lab.lab1.caso_imagen`: pasabajos espacial propio y métricas

| Módulo de origen | Función | Argumentos | Resultado |
|---|---|---|---|
| `pasabajos_espacial` | `nucleo_gaussiano(sigma, truncar=4.0)` | `sigma` > 0 (píxeles); `truncar` > 0 (semiancho en unidades de sigma) | vector simétrico de `2 * int(truncar * sigma + 0.5) + 1` coeficientes con suma 1 |
| | `pasabajos_gaussiano(imagen, sigma, truncar=4.0)` | matriz 2D finita; `sigma` en píxeles | matriz float de la misma forma. Convolución separable propia (filas y luego columnas) con bordes circulares. Coincide con `scipy.ndimage.gaussian_filter(imagen, sigma, mode="wrap")` a 1e-10 |
| `metrics` | `psnr(reference, image, data_range=1.0)` | dos matrices 2D de la misma forma; `data_range` > 0 es el rango nominal | PSNR en dB (`inf` si son idénticas) |
| | `ssim(reference, image, data_range=1.0)` | igual; lado mínimo de 7 píxeles | SSIM medio con ventana de 7 × 7, en [−1, 1] |

#### `psi_lab.lab1.caso_imagen`: muestreo espacial (`spatial`)

| Función | Argumentos | Resultado |
|---|---|---|
| `zone_plate(size)` | `size` entero >= 1 (píxeles) | matriz `size × size` con intensidades en [0, 1] y fase nula en el píxel central |
| `downsample(image, factor)` | matriz 2D no vacía; `factor` entero >= 1 | matriz con una fila y columna de cada `factor`, desde el píxel (0, 0) |
| `separable_fir(image, kernel)` | matriz 2D; `kernel`: vector FIR de longitud impar | matriz float de la misma forma; filas y luego columnas, con bordes reflejados |
| `antialias_kernel(factor)` | `factor` entero >= 2 | FIR pasabajos de Hamming de `20 * factor + 1` coeficientes, con corte `0.4 / factor` ciclos/píxel |
| `downsample_antialiased(image, factor)` | matriz 2D; `factor` entero >= 2 | imagen filtrada con `antialias_kernel` y luego submuestreada |

#### `psi_lab.lab1.caso_imagen`: datos y evaluación (`datos`, `restoration_evaluation`)

| Función | Argumentos | Resultado |
|---|---|---|
| `load_sampling_photo()` | ninguno | fotografía de cámara de `skimage.data` como matriz float en [0, 1] (sin descarga) |
| `load_periodic_photo(data_dir="data")` | directorio de caché | fotografía con trama periódica como matriz float en [0, 1]. Requiere red en la primera ejecución; luego se reutiliza la copia de `data/` y se verifica su SHA256 (`ValueError` si no coincide) |
| `benchmark_restorations(reference, components)` | imagen gris de rango nominal 1 y tonos `(amplitud, u, v)` en ciclos/píxel | lista de `(método, PSNR en dB, SSIM)` para `Input`, `Ideal notch`, `Gaussian notch` y `Gaussian low-pass` |
| `evaluate_real_photo(photo, figure_path, table_path)` | imagen observada, ruta del PNG y ruta del CSV | guarda la figura y la medición del cambio de energía local en dB; no devuelve valor |

#### Integrante 4

El servicio `lab1` ejecuta los experimentos de restauración y muestreo. En `restoration_evaluation`, `benchmark_restorations(reference, components)` recibe una imagen gris de rango nominal 1 y tonos `(amplitud, u, v)` en ciclos por píxel. Devuelve método, PSNR en dB y SSIM. `run_restoration_evaluation(output_dir)` guarda la tabla C3, la figura del caso real y la medición de energía C4. Para obtener la fotografía por primera vez se requiere conexión; las ejecuciones posteriores reutilizan la copia verificada de `data/`.

El experimento C5 genera `out/zone_plate.png` y `out/camera.png` con reducciones por 2 y por 4, con y sin el FIR del equipo.
