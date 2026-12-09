"""Figuras del análisis espectral (integrante 3)."""

import matplotlib
import numpy as np
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage import color, data

from psi_lab.lab1.analisis_espectral import ( espectro_2d, fase, intercambiar_fase, magnitud_log)

from psi_lab.lab1.ruido_periodico import interferencia_periodica

from psi_lab.lab1.pasabajos_espacial import pasabajos_gaussiano
from psi_lab.lab1.metrics import psnr, ssim
from psi_lab.lab1.notch import filtro_notch

from psi_lab.lab1.ruido_periodico import posiciones_pico

from pathlib import Path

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

def comparar_notch_pasabajos(ruta="out/fig_notch_vs_pasabajos.png"):
    import os
    img = data.camera() / 255.0
    n = img.shape[0]
    ruidosa, _ = interferencia_periodica(
        img, [(0.15, 60 / n, 40 / n), (0.10, -30 / n, 90 / n)])

    resultados = [("Con interferencia", ruidosa)]
    ideal, picos, _ = filtro_notch(ruidosa, radio=3, tipo="ideal")
    gauss, _, _ = filtro_notch(ruidosa, radio=2, tipo="gaussiano")
    resultados += [("Notch ideal", ideal), ("Notch gaussiano", gauss),
                   ("Pasabajos gaussiano", pasabajos_gaussiano(ruidosa, 2))]

    fig, ejes = plt.subplots(1, 4, figsize=(16, 4.5))
    for eje, (titulo, im) in zip(ejes, resultados):
        eje.imshow(im, cmap="gray", vmin=0, vmax=1)
        # Ambas métricas usan la misma salida sin recorte que la tabla del caso C3.
        eje.set_title(f"{titulo}\nPSNR {psnr(img, im):.1f} dB, SSIM {ssim(img, im):.3f}")
        eje.axis("off")
    fig.tight_layout()
    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    fig.savefig(ruta, dpi=150)
    plt.close(fig)
    print("picos detectados:", picos)
    return ruta

from psi_lab.lab1.notch import detectar_picos


def figura_picos_detectados(ruta="out/fig_picos_detectados.png"):
    import os
    img = data.camera() / 255.0
    n = img.shape[0]
    ruidosa, _ = interferencia_periodica(
        img, [(0.15, 60 / n, 40 / n), (0.10, -30 / n, 90 / n)])
    picos = detectar_picos(ruidosa)
    cy = cx = n // 2

    fig, eje = plt.subplots(figsize=(6, 6))
    eje.imshow(magnitud_log(espectro_2d(ruidosa)), cmap="gray")
    for r, c in picos:
        for rr, cc in [(r, c), (2 * cy - r, 2 * cx - c)]:
            eje.scatter(cc, rr, s=400, facecolors="none", edgecolors="red")
    eje.set_title("Picos detectados (y sus simétricos)")
    eje.axis("off")
    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    fig.savefig(ruta, dpi=150)
    plt.close(fig)
    return ruta

from psi_lab.lab1.notch import mascara_notch, aplicar_mascara


def barrido_radio(ruta="out/fig_barrido_radio.png"):
    import os
    img = data.camera() / 255.0
    n = img.shape[0]
    radios = [1, 2, 3, 5, 8, 12]
    casos = {
        "frecuencia entera": [(0.15, 60 / n, 40 / n), (0.10, -30 / n, 90 / n)],
        "frecuencia no entera": [(0.15, 60.4 / n, 40.3 / n),
                                 (0.10, -30.5 / n, 90.2 / n)],
    }
    fig, ejes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for eje, (nombre, comps) in zip(ejes, casos.items()):
        ruidosa, _ = interferencia_periodica(img, comps)
        picos = detectar_picos(ruidosa)
        for tipo in ("ideal", "gaussiano"):
            valores = [psnr(img, aplicar_mascara(
                ruidosa, mascara_notch(img.shape, picos, r, tipo))) for r in radios]
            eje.plot(radios, valores, "o-", label=f"notch {tipo}")
        mejor_pb = max(psnr(img, pasabajos_gaussiano(ruidosa, s))
                       for s in (1, 2, 3, 5))
        eje.axhline(mejor_pb, color="gray", linestyle="--", label="mejor pasabajos")
        eje.set_title(nombre)
        eje.set_xlabel("radio / σ del notch [bins]")
        eje.grid(alpha=0.3)
    ejes[0].set_ylabel("PSNR [dB]")
    ejes[0].legend()
    fig.tight_layout()
    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    fig.savefig(ruta, dpi=150)
    plt.close(fig)
    return ruta

def ejecutar(salida, rapido=False):
    """
    Con rapido=True reduce el barrido del umbral
    """
    salida = Path(salida)
    return [
        figura_intercambio_fase(salida / "fig_intercambio_fase.png"),
        figura_ruido_periodico(salida / "fig_ruido_periodico.png"),
        figura_picos_detectados(salida / "fig_picos_detectados.png"),
        comparar_notch_pasabajos(salida / "fig_notch_vs_pasabajos.png"),
        barrido_radio(salida / "fig_barrido_radio.png"),
        barrido_umbral(salida / "fig_barrido_umbral.png", rapido=rapido),
        figura_limitaciones(salida / "fig_limitaciones.png"),
    ]
def barrido_umbral(ruta="out/fig_barrido_umbral.png", rapido=False):
    import os
    n = 512
    umbrales = [1, 1.5, 3] if rapido else [0.5, 1, 1.5, 2, 2.5, 3, 4, 5]
    amplitudes = [0.02] if rapido else [0.005, 0.01, 0.02, 0.05]
    frecs = [(60 / n, 40 / n), (-30 / n, 90 / n)]
    esperados = set()
    for u0, v0 in frecs:
        esperados |= set(posiciones_pico((n, n), u0, v0))

    imagenes = {"camera": data.camera() / 255.0,
                "astronaut": color.rgb2gray(data.astronaut())}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))

    for nombre, img in imagenes.items():
        falsos = [len(detectar_picos(img, umbral=u)) for u in umbrales]
        ax1.plot(umbrales, falsos, "o-", label=nombre)
    ax1.set_yscale("symlog")
    ax1.set_title("Falsos positivos en imagen limpia")
    ax1.set_xlabel("umbral"); ax1.set_ylabel("picos detectados")
    ax1.axvline(1.5, color="gray", linestyle="--")
    ax1.legend(); ax1.grid(alpha=0.3)

    img = imagenes["camera"]
    for A in amplitudes:
        ruidosa, _ = interferencia_periodica(img, [(A, *f) for f in frecs])
        ok = [sum(p in esperados for p in detectar_picos(ruidosa, umbral=u))
              for u in umbrales]
        ax2.plot(umbrales, ok, "o-", label=f"A = {A}")
    ax2.set_title("Picos reales detectados (de 2), camera")
    ax2.set_xlabel("umbral"); ax2.set_ylabel("detectados")
    ax2.axvline(1.5, color="gray", linestyle="--")
    ax2.legend(); ax2.grid(alpha=0.3)

    fig.tight_layout()
    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    fig.savefig(ruta, dpi=150)
    plt.close(fig)
    return ruta

def figura_limitaciones(ruta="out/fig_limitaciones.png"):
    import os
    img = data.camera() / 255.0
    n = img.shape[0]
    ruidosa, _ = interferencia_periodica(
        img, [(0.15, 60 / n, 40 / n), (0.10, -30 / n, 90 / n)])
    picos = detectar_picos(ruidosa)

    casos = [("ideal", 2, "ideal, r = 2"),
             ("ideal", 17, "ideal, r = 17"),
             ("gaussiano", 12, "gaussiano, σ = 12 (misma área)")]
    fig, ejes = plt.subplots(2, 3, figsize=(13, 8.5))
    for j, (tipo, radio, titulo) in enumerate(casos):
        salida = aplicar_mascara(
            ruidosa, mascara_notch(img.shape, picos, radio, tipo))
        ejes[0, j].imshow(np.clip(salida, 0, 1), cmap="gray", vmin=0, vmax=1)
        ejes[0, j].set_title(f"{titulo}\nPSNR {psnr(img, np.clip(salida, 0, 1)):.1f} dB")
        ejes[1, j].imshow(salida - img, cmap="gray", vmin=-0.05, vmax=0.05)
        ejes[1, j].set_title("error (escala ±0,05)")
        ejes[0, j].axis("off"); ejes[1, j].axis("off")
    fig.tight_layout()
    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    fig.savefig(ruta, dpi=150)
    plt.close(fig)
    return ruta

if __name__ == "__main__":
    for ruta in ejecutar(Path("out")):
        print(ruta)
