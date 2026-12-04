import numpy as np
import pytest

from psi_lab.lab1.metrics import psnr
from psi_lab.lab1.notch import (
    aplicar_mascara, detectar_picos, filtro_notch, mascara_notch)
from psi_lab.lab1.ruido_periodico import (
    interferencia_periodica, posiciones_pico)

N = 128


def _base():
    """Imagen suave y determinista, sin picos espectrales propios."""
    y, x = np.mgrid[0:N, 0:N]
    base = np.zeros((N, N))
    for cy, cx, s, a in [(40, 50, 14, .8), (90, 80, 20, .6),
                         (60, 100, 10, .5), (100, 30, 12, .7)]:
        base += a * np.exp(-((y - cy) ** 2 + (x - cx) ** 2) / (2 * s ** 2))
    return base / base.max()


def test_imagen_sin_interferencia_no_tiene_picos():
    assert detectar_picos(_base()) == []


def test_detecta_las_posiciones_esperadas():
    comps = [(0.2, 10 / N, 6 / N), (0.15, -14 / N, 20 / N)]
    ruidosa, _ = interferencia_periodica(_base(), comps)
    esperadas = set()
    for _, u0, v0 in comps:
        esperadas |= set(posiciones_pico((N, N), u0, v0))
    picos = detectar_picos(ruidosa)
    assert len(picos) == len(comps)
    # cada pico detectado es uno de los dos gemelos de una interferencia
    assert all(p in esperadas for p in picos)


@pytest.mark.parametrize("tipo", ["ideal", "gaussiano"])
def test_notch_elimina_la_interferencia(tipo):
    base = _base()
    ruidosa, _ = interferencia_periodica(base, [(0.2, 10 / N, 6 / N)])
    limpia, _, _ = filtro_notch(ruidosa, radio=2, tipo=tipo)
    antes, despues = psnr(base, ruidosa), psnr(base, limpia)
    assert despues > 40 and despues > antes + 20   # umbral definido por el grupo


def test_mascara_simetrica_y_en_rango():
    H = mascara_notch((N, N), [(70, 74)], 3, "gaussiano")
    assert H.min() >= 0 and H.max() <= 1
    cy = cx = N // 2
    assert np.isclose(H[70, 74], H[2 * cy - 70, 2 * cx - 74])
    assert H[70, 74] < 1e-12 and H[0, 0] > 0.99


def test_salida_real_y_mismo_tamano():
    out = aplicar_mascara(_base(), mascara_notch((N, N), [(70, 74)], 2))
    assert out.shape == (N, N) and np.isrealobj(out)


def test_tipo_invalido():
    with pytest.raises(ValueError):
        mascara_notch((N, N), [(70, 74)], 2, "otro")