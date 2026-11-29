# Convolución, filtros FIR por ventana y entorno reproducible

## 1. Tarea 3: convolución

### 1.1 Métodos

La convolución lineal de x (N muestras) y h (M muestras) es, por definición,

    y[n] = Σ_k h[k] · x[n − k],    n = 0, …, N + M − 2,

de longitud L = N + M − 1. `convolucion_directa` la evalúa acumulando `y[k : k+N] += h[k]·x` para cada coeficiente de la secuencia más corta, con costo O(N·M).

`convolucion_fft` usa el teorema de convolución: la DFT del producto circular es el producto de las DFT. Como la DFT corresponde a una convolución circular, se completan x y h con ceros hasta nfft, la menor potencia de dos con nfft ≥ L, y se calcula y = IDFT(DFT(x)·DFT(h)), truncada a L muestras. La FFT es propia (`fft_radix2`): una permutación de bits invertidos seguida de log₂ nfft etapas de mariposas

    X[k] = P[k] + w·I[k],   X[k + s/2] = P[k] − w·I[k],   w = exp(−2jπk/s),

vectorizadas con NumPy; la inversa se obtiene con ifft(X) = conj(fft(conj(X)))/n. El costo total es O(L log L) frente a O(N·M) de la forma directa. Para longitudes que no son potencia de dos la FFT recurre a la DFT de O(N²) del módulo `dft`, caso que `convolucion_fft` nunca alcanza porque siempre rellena a una potencia de dos.

### 1.2 Convolución lineal frente a circular (Tarea 3.2)

Una convolución circular de período P suma copias de la lineal desplazadas múltiplos de P. Si P < L, la cola de la lineal (índices ≥ P) se pliega sobre el inicio: aliasing temporal. Por eso el relleno a nfft ≥ N + M − 1 es condición necesaria para que la vía FFT coincida con la convolución lineal. Para mostrarlo, `convolucion_fft(x, h, rellenar=False)` no rellena y devuelve la circular de longitud max(N, M).

En el experimento, x tiene N = 64 muestras con un pulso rectangular en las posiciones 48 a 57, y h es una exponencial decreciente de M = 24 muestras (0.85ⁿ). La lineal tiene 87 muestras; sus 23 últimas quedan fuera de la ventana de 64 y, en la circular, reaparecen sumadas sobre las muestras 0 a 22, donde la señal lineal es nula (figura `t3_lineal_vs_circular.png`). El experimento verifica que la circular coincide con la lineal plegada (error máximo < 10⁻⁹), y las pruebas unitarias comprueban la igualdad con `ifft(fft(x)·fft(h, N))` de NumPy.

### 1.3 Costo (Tarea 3.3)

Se midió el tiempo (mediana de 7 repeticiones con `time.perf_counter`) con x de N = 4096 muestras y M en una grilla logarítmica de 2 a 4096 (`t3_tiempos.png`, `t3_tiempos.csv`). La forma directa crece linealmente con M (0.011 ms con M = 2; 8.56 ms con M = 4096). La FFT es prácticamente constante, cerca de 1.78 ms, porque el tamaño nfft = 8192 no cambia en toda la grilla (L > 4096 para M ≥ 2). El cruce medido ocurre en **M ≈ 853** coeficientes (interpolación log-log, `t3_cruce.md`): por debajo conviene la forma directa y por encima la FFT. El valor depende de la implementación (bucle de Python con operaciones vectorizadas frente a una FFT radix-2 propia); `filtrar` usa la convolución directa para M < 1024 y la FFT en caso contrario (`UMBRAL_FFT`), coherente con ese cruce.

## 2. Tarea 4: filtros FIR por ventana

### 2.1 Diseño

El pasabajos ideal de corte fc tiene respuesta al impulso h_id[m] = (2fc/fs)·sinc(2fc·m/fs), con m = n − (N−1)/2. Se trunca a N coeficientes, se multiplica por una ventana w[n] (rectangular, Hamming 0.54 − 0.46 cos(2πn/(N−1)) o Hann 0.5 − 0.5 cos(2πn/(N−1))) y se normaliza para que Σh = 1 (ganancia unitaria en continua). Los coeficientes son simétricos, de modo que la fase es lineal y el retardo es (N−1)/2 muestras, que `filtrar` compensa.

Los demás tipos se obtienen por inversión espectral, con δ el impulso en el centro:

- Pasaaltos: h_pa = δ − h_pb(fc). Como H_pb(0) = 1, resulta H_pa(0) = 0 y H_pa(fs/2) ≈ 1.
- Pasabanda: h_pbanda = h_pb(f₂) − h_pb(f₁), que deja pasar entre f₁ y f₂.
- Rechazabanda: h_rb = δ − h_pbanda.

Los tipos pasaaltos y rechazabanda exigen N impar: con N par la simetría implica H(fs/2) = 0 y no se puede lograr ganancia unitaria en Nyquist.

### 2.2 Tipos de filtro (Tarea 4.1)

Con fs = 1000 Hz, fc = 100 Hz, banda 150–300 Hz, N = 101 y ventana de Hamming (`t4_tipos.png`), se eligió N = 101 porque el ancho de transición de Hamming, ≈ 3.3·fs/N = 32.7 Hz, es una fracción pequeña de la banda de 150 Hz y de la distancia entre fc y los bordes, de modo que las bandas de paso y de rechazo quedan bien separadas. Las pruebas verifican banda de paso dentro de 1 ± 0.01 y rechazo inferior a −40 dB a una distancia de 3.3·fs/N de los bordes. En el rechazabanda la profundidad en el centro es el rizado de la banda de paso del pasabanda: |H(225 Hz)| ≈ 4·10⁻⁴ (−68 dB) con N = 101 y ≈ 1.2·10⁻³ (−58 dB) con N = 201, en ambos casos bajo −40 dB; la prueba unitaria usa N = 201.

### 2.3 Efecto de la ventana y de N (Tarea 4.2)

Se diseñó un pasabajos con fc = 100 Hz, fs = 1000 Hz, N ∈ {21, 51, 101, 201} y tres ventanas (`t4_ventanas.png`). Sobre una grilla de 16384 frecuencias se midió: f_p, primera frecuencia con |H| < −1 dB; f_r, primer mínimo local de |H| por encima de fc; Δf = f_r − f_p; y la atenuación A_r = −máx_{f ≥ f_r} 20 log₁₀|H|. Resultados (`t4_tabla.md`):

| Ventana | N | f_p (Hz) | f_r (Hz) | Δf medido (Hz) | Δf·N/fs | A_r medida (dB) | Δf teórico (Hz) | A_r teórica (dB) |
|---|---|---|---|---|---|---|---|---|
| rect | 21 | 83.1 | 131.2 | 48.1 | 1.01 | 21.9 | 42.9 | 21 |
| rect | 51 | 90.3 | 112.4 | 22.0 | 1.12 | 22.1 | 17.6 | 21 |
| rect | 101 | 95.9 | 106.1 | 10.3 | 1.04 | 21.2 | 8.9 | 21 |
| rect | 201 | 97.9 | 103.1 | 5.2 | 1.04 | 21.1 | 4.5 | 21 |
| hamming | 21 | 55.5 | 186.0 | 130.5 | 2.74 | 51.1 | 157.1 | 53 |
| hamming | 51 | 82.3 | 134.6 | 52.2 | 2.66 | 52.1 | 64.7 | 53 |
| hamming | 101 | 91.3 | 117.3 | 26.1 | 2.63 | 52.9 | 32.7 | 53 |
| hamming | 201 | 95.6 | 108.7 | 13.1 | 2.63 | 53.5 | 16.4 | 53 |
| hann | 21 | 50.6 | 183.8 | 133.2 | 2.80 | 44.4 | 147.6 | 44 |
| hann | 51 | 81.3 | 133.5 | 52.2 | 2.66 | 44.0 | 60.8 | 44 |
| hann | 101 | 90.6 | 116.7 | 26.1 | 2.64 | 43.9 | 30.7 | 44 |
| hann | 201 | 95.3 | 108.4 | 13.1 | 2.63 | 43.9 | 15.4 | 44 |

Observaciones:

- La atenuación mínima depende de la ventana y no de N: ≈ 21 dB (rectangular), ≈ 44 dB (Hann) y ≈ 53 dB (Hamming), en acuerdo con las referencias teóricas. Aumentar N no mejora el rechazo, solo estrecha la transición.
- El ancho de transición es inversamente proporcional a N: Δf·N/fs es casi constante para cada ventana (≈ 1.0–1.1 para rectangular y ≈ 2.6–2.8 para Hamming y Hann). Duplicar N reduce Δf a la mitad.
- Las constantes teóricas (0.9, 3.1, 3.3) usan otra definición de transición (de borde de banda de paso a borde de rechazo en dB), por lo que los valores medidos difieren: la definición aquí adoptada (f_p a −1 dB hasta el primer nulo) da Δf·N/fs ≈ 2.6 para Hamming y Hann, menor que 3.3 y 3.1. Para Hamming y Hann los anchos medidos son entre 15 y 20 % inferiores a la referencia, y la tendencia entre ventanas se conserva: la rectangular es la de transición más estrecha pero peor rechazo, mientras que Hamming y Hann compran rechazo con un ancho de transición ≈ 2.6 veces mayor.
- Con N = 21 la transición de Hamming y Hann (≈ 130 Hz) es comparable a fc y el filtro ya no tiene banda de paso plana (f_p ≈ 50 Hz).

Para el resto del informe se usa Hamming con N = 101: ofrece ≈ 53 dB de rechazo, una transición de ≈ 26 Hz (fc/4) y un costo de 101 productos por muestra.

### 2.4 Chirp (Tarea 4.3)

La señal es un chirp lineal de 0 a 500 Hz en T = 2 s con fs = 1000 Hz, de frecuencia instantánea f(t) = 250·t, filtrada con el pasabajos de fc = 100 Hz y N = 101 (`t4_chirp.png`). La frecuencia de corte se alcanza en t = fc/250 = 0.4 s y la banda de transición (fc ± 3.3·fs/(2N), es decir 83.7 a 116.3 Hz) corresponde a t ∈ [0.335, 0.465] s. La salida conserva la amplitud hasta ≈ 0.33 s, se atenúa a la mitad en t ≈ 0.4 s (−6 dB en fc) y es prácticamente nula después de ≈ 0.5 s. La envolvente estimada (rectificación y pasabajos de 20 Hz) sigue la ganancia teórica |H(f(t))| evaluada con `respuesta_frecuencia`, lo que confirma que el filtro actúa como barrido de su propia respuesta en frecuencia. No se observa desplazamiento temporal de la salida gracias a la compensación del retardo. En t < 0.1 s la envolvente medida tiene un transitorio atribuible al método de estimación (el pasabajos de 20 Hz y la señal cero fuera del intervalo), no al filtro.

## 3. Entorno reproducible

- `pyproject.toml` (setuptools, Python ≥ 3.11): dependencias numpy, matplotlib, scikit-image y pillow; el extra `test` agrega pytest y scipy, usado solo como referencia en las pruebas. Instalación con `pip install -e '.[test]'`.
- `Dockerfile` basado en `python:3.12-slim`, con `MPLBACKEND=Agg` para generar figuras sin pantalla.
- `compose.yaml` define dos servicios: `tests` (ejecuta `pytest`) y `lab1` (ejecuta `python -m psi_lab.lab1.reproducir --salida /app/out`, con `./out` y `./data` montados como volúmenes).
- `.github/workflows/ci.yml` ejecuta `pytest` en Python 3.11 y 3.12, y construye la imagen y corre las pruebas con Docker Compose en cada push y pull request.
- `reproducir.py` ejecuta una lista explícita de módulos de experimentos con semillas fijas; un fallo detiene el comando con código distinto de cero. Los datos no se versionan y las pruebas usan solo señales sintéticas.
