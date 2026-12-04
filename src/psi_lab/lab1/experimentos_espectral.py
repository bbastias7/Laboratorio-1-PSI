"""Figuras del análisis espectral (integrante 3)."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage import color, data

from psi_lab.lab1.analisis_espectral import (
    espectro_2d, fase, intercambiar_fase, magnitud_log)

from psi_lab.lab1.ruido_periodico import interferencia_periodica


def figura_intercambio_fase(ruta="out/fig_intercambio_fase.png"):
    A = data.camera() / 255.0
    B = color.rgb2gray(data.astronaut())
    ab, ba = intercambiar_fase(A, B)

    paneles = [
        (A, "A: camera"),
        (magnitud_log(espectro_2d(A)), "log|F| de A"),
        (fase(espectro_2d(A)), "Fase de A"),
        (B, "B: astronaut"),
        (ab, "|A| con fase de B"),
        (ba, "|B| con fase de A"),
    ]
    fig, ejes = plt.subplots(2, 3, figsize=(10, 7))
    for eje, (imagen, titulo) in zip(ejes.ravel(), paneles):
        eje.imshow(imagen, cmap="gray")
        eje.set_title(titulo)
        eje.axis("off")
    fig.tight_layout()
    import os
    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    fig.savefig(ruta, dpi=150)
    plt.close(fig)
    return ruta


def figura_ruido_periodico(ruta="out/fig_ruido_periodico.png"):
    import os
    img = data.camera() / 255.0
    n = img.shape[0]
    comps = [(0.15, 60 / n, 40 / n), (0.10, -30 / n, 90 / n)]
    ruidosa, _ = interferencia_periodica(img, comps)

    paneles = [
        (img, "Original"),
        (ruidosa, "Con interferencia periódica"),
        (magnitud_log(espectro_2d(img)), "log|F| original"),
        (magnitud_log(espectro_2d(ruidosa)), "log|F| con interferencia"),
    ]
    fig, ejes = plt.subplots(2, 2, figsize=(9, 9))
    for eje, (imagen, titulo) in zip(ejes.ravel(), paneles):
        eje.imshow(imagen, cmap="gray")
        eje.set_title(titulo)
        eje.axis("off")
    fig.tight_layout()
    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    fig.savefig(ruta, dpi=150)
    plt.close(fig)
    return ruta

if __name__ == "__main__":
    print(figura_intercambio_fase())
    print(figura_ruido_periodico())