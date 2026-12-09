"""Punto de entrada público del caso aplicado C (imágenes).

Caso: restauración de imágenes con interferencia periódica y muestreo
espacial. Las tareas se asocian a las siguientes funciones:

* C1, análisis espectral 2D: ``espectro_2d``, ``magnitud_log``, ``fase`` e
  ``intercambiar_fase``.
* C2, interferencia periódica y filtro notch: ``interferencia_periodica``,
  ``posiciones_pico``, ``detectar_picos``, ``mascara_notch``,
  ``aplicar_mascara`` y ``filtro_notch``.
* C3, comparación con un pasabajos espacial y métricas: ``nucleo_gaussiano``,
  ``pasabajos_gaussiano`` (convolución propia), ``psnr``, ``ssim`` y
  ``benchmark_restorations``.
* C4, fotografía real con trama periódica: ``load_periodic_photo`` y
  ``evaluate_real_photo``.
* C5, muestreo espacial y aliasing: ``zone_plate``, ``downsample``,
  ``separable_fir``, ``antialias_kernel``, ``downsample_antialiased`` y
  ``load_sampling_photo``.
* C6, informe: tablas y figuras generadas por ``psi_lab.lab1.reproducir``.

Usos auxiliares de bibliotecas: ``scipy.ndimage`` (máximo local y mediana en
``detectar_picos``) y ``skimage.metrics`` (SSIM). El pasabajos gaussiano no
depende de ellas.
"""

from psi_lab.lab1.analisis_espectral import (
    espectro_2d, fase, intercambiar_fase, magnitud_log)
from psi_lab.lab1.datos import load_periodic_photo, load_sampling_photo
from psi_lab.lab1.metrics import psnr, ssim
from psi_lab.lab1.notch import (
    aplicar_mascara, detectar_picos, filtro_notch, mascara_notch)
from psi_lab.lab1.pasabajos_espacial import nucleo_gaussiano, pasabajos_gaussiano
from psi_lab.lab1.restoration_evaluation import (
    benchmark_restorations, evaluate_real_photo)
from psi_lab.lab1.ruido_periodico import interferencia_periodica, posiciones_pico
from psi_lab.lab1.spatial import (
    antialias_kernel, downsample, downsample_antialiased, separable_fir,
    zone_plate)

__all__ = [
    "espectro_2d", "magnitud_log", "fase", "intercambiar_fase",
    "interferencia_periodica", "posiciones_pico",
    "detectar_picos", "mascara_notch", "aplicar_mascara", "filtro_notch",
    "psnr", "ssim",
    "zone_plate", "downsample", "separable_fir", "antialias_kernel",
    "downsample_antialiased",
    "load_sampling_photo", "load_periodic_photo",
    "benchmark_restorations", "evaluate_real_photo",
    "nucleo_gaussiano", "pasabajos_gaussiano",
]
