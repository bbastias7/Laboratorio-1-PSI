"""Pasabajos gaussiano espacial por convolución propia (Tarea C3).

Núcleo gaussiano unidimensional y filtrado separable de imágenes con bordes
circulares, usando ``convolucion_directa`` de la parte común (solo NumPy).
Reproduce el filtro gaussiano de referencia de SciPy con bordes circulares
(``mode="wrap"``), que se usa solo en las pruebas.
"""

import numpy as np

from psi_lab.lab1.convolucion import convolucion_directa


def nucleo_gaussiano(sigma, truncar=4.0):
    """Construye el núcleo gaussiano 1D normalizado.

    El radio es ``int(truncar * sigma + 0.5)`` y el núcleo tiene
    ``2 * radio + 1`` coeficientes ``exp(-n^2 / (2 sigma^2))`` con suma 1.

    Parámetros:
        sigma: Desviación estándar en píxeles, mayor que 0.
        truncar: Semiancho del núcleo en unidades de sigma, mayor que 0.

    Retorna:
        Vector simétrico de longitud impar con suma 1.
    """
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma debe ser positivo y finito")
    if not np.isfinite(truncar) or truncar <= 0:
        raise ValueError("truncar debe ser positivo y finito")
    radio = int(truncar * sigma + 0.5)
    n = np.arange(-radio, radio + 1, dtype=float)
    nucleo = np.exp(-0.5 * (n / sigma) ** 2)
    return nucleo / nucleo.sum()


def _filtrar_filas_circular(imagen, nucleo):
    """Convoluciona cada fila con el núcleo simétrico usando bordes circulares.

    Cada fila se extiende circularmente en ``radio`` muestras por lado y las
    filas se encadenan en un solo vector. La convolución lineal propia se
    calcula una vez y se descarta el margen de cada fila, que es la única
    zona donde se mezclan filas vecinas.
    """
    radio = nucleo.size // 2
    filas, columnas = imagen.shape
    extendida = np.pad(imagen, ((0, 0), (radio, radio)), mode="wrap")
    largo = columnas + 2 * radio
    y = convolucion_directa(extendida.reshape(-1), nucleo)
    # El retardo del núcleo centrado es ``radio``; el margen izquierdo suma otro.
    return y[2 * radio : 2 * radio + filas * largo].reshape(filas, largo)[:, :columnas]


def pasabajos_gaussiano(imagen, sigma, truncar=4.0):
    """Aplica un pasabajos gaussiano separable con bordes circulares.

    Convoluciona las filas y luego las columnas con ``nucleo_gaussiano``.
    Equivale al filtro gaussiano de referencia con bordes circulares.

    Parámetros:
        imagen: Matriz 2D real no vacía y finita.
        sigma: Desviación estándar del núcleo en píxeles, mayor que 0.
        truncar: Semiancho del núcleo en unidades de sigma.

    Retorna:
        Matriz float64 de la misma forma que ``imagen``.
    """
    imagen = np.asarray(imagen, dtype=float)
    if imagen.ndim != 2 or imagen.size == 0:
        raise ValueError("imagen debe ser una matriz 2D no vacía")
    if not np.isfinite(imagen).all():
        raise ValueError("imagen debe contener solo valores finitos")
    nucleo = nucleo_gaussiano(sigma, truncar)
    por_filas = _filtrar_filas_circular(imagen, nucleo)
    return _filtrar_filas_circular(por_filas.T, nucleo).T
