# Evaluación de calidad y aliasing espacial

## Interferencia controlada

Sobre la fotografía *camera* (512 × 512 píxeles, intensidades entre 0 y 1) sumamos dos cosenos de amplitudes 0,15 y 0,10. En la primera condición situamos sus frecuencias en los índices espectrales (60, 40) y (−30, 90). En la segunda desplazamos los tonos a (60,4; 40,3) y (−30,5; 90,2), donde la energía se reparte entre varios bins. Ambas máscaras notch usan los mismos picos detectados automáticamente. El radio del notch ideal es 3 bins y la desviación del gaussiano es 2 bins. Como comparación espacial usamos un pasabajos gaussiano de desviación 2 píxeles.

Con referencia limpia calculamos el error cuadrático medio entre imágenes y el PSNR como $10\log_{10}(1/\mathrm{ECM})$. Calculamos el SSIM con ventanas de 7 × 7 y rango nominal 1. Ambas métricas utilizan la misma salida sin recortar. Los valores proceden de [la tabla generada por el experimento](../out/c3_restoration_metrics.csv).

| Método | PSNR centrado (dB) | SSIM centrado | PSNR entre bins (dB) | SSIM entre bins |
| --- | ---: | ---: | ---: | ---: |
| Entrada con interferencia | 17,89 | 0,2165 | 17,89 | 0,2154 |
| Notch ideal | 53,65 | 0,9978 | 28,14 | 0,7663 |
| Notch gaussiano | 56,99 | 0,9990 | 27,23 | 0,7665 |
| Pasabajos gaussiano | 24,83 | 0,5548 | 24,84 | 0,5588 |

El notch gaussiano logra el mayor PSNR cuando la energía está concentrada en bins enteros. Al desplazar los tonos, parte de la interferencia queda fuera de las zonas de rechazo y ambos notch pierden eficacia. En esa condición, el ideal gana 0,90 dB frente al gaussiano y sus SSIM son casi iguales. El pasabajos atenúa también componentes útiles de la fotografía.

## Caso real sin referencia limpia

Procesamos la imagen de 640 × 471 píxeles del [tutorial de OpenCV](https://docs.opencv.org/4.5.5/d2/d0b/tutorial_periodic_noise_removing_filter.html). Para estimar el fondo espectral, el detector del equipo compara cada máximo con la mediana de su entorno de 21 × 21. Los dos pares más prominentes superan 4,2 unidades logarítmicas sobre ese fondo. Un umbral de 2,5 incluye además máximos secundarios de la trama. Aplicamos un notch gaussiano de desviación 2 bins alrededor de cada máximo y su simétrico. Este ancho conserva frecuencias vecinas a pocos bins del pico y reduce el riesgo de borrar texturas próximas.

En la [comparación de la fotografía, el recorte y el espectro](../out/c4_real_restoration.png) se atenúa la trama de la mejilla y todavía se distinguen el contorno de la nariz y el límite del cabello. Persisten textura residual y una línea horizontal. Para cuantificar el resultado, sumamos $|F|^2$ en la unión de discos de radio 4 bins alrededor de los ocho pares detectados. El cambio $10\log_{10}(E_{después}/E_{antes})$ fue **−13,30 dB**, equivalente a una reducción aproximada del 95,3 % de energía en esas zonas. La medición describe la atenuación local. Sin una captura limpia, sigue siendo incierto cuánto detalle auténtico compartía esas frecuencias. [Medición reproducible](../out/c4_spectral_energy.csv)

## Aliasing al reducir una imagen

Generamos una *zone plate* de $M=256$ con intensidad $I(x,y)=[1+\cos(\pi(x^2+y^2)/M)]/2$ y repetimos el ensayo en *camera*. Al conservar una de cada $k$ filas y columnas, el límite de Nyquist por eje pasa a $1/(2k)$ ciclos por píxel original. Para el filtrado previo aplicamos el FIR Hamming del equipo por filas y columnas, con bordes reflejados. Para $k=2$ usamos corte 0,20 y 41 coeficientes; para $k=4$, corte 0,10 y 81 coeficientes. El margen hasta los nuevos límites de 0,25 y 0,125 deja espacio para la transición. La respuesta máxima medida en la banda de rechazo fue de −53,6 y −52,6 dB, respectivamente.

En la [zone plate](../out/zone_plate.png), la frecuencia local crece al alejarse del centro. Al diezmar directamente, las componentes que exceden el nuevo Nyquist se pliegan y forman anillos falsos, visibles más cerca del centro al reducir por 4. El FIR conserva los anillos centrales y lleva la periferia hacia su gris medio. En la [fotografía](../out/camera.png), el filtrado reduce el escalonado de las patas del trípode a costa de suavizar la textura fina del pasto. La pérdida de detalle muestra el límite de resolución de la nueva cuadrícula.
