import numpy as np
import pytest

from psi_lab.lab1.convolucion import (
    convolucion_directa,
    convolucion_fft,
    fft_radix2,
    ifft_radix2,
)

LONGITUDES = [(1, 1), (1, 7), (7, 1), (5, 5), (16, 3), (3, 16), (37, 11), (11, 37), (64, 24)]


def _real(rng, n):
    return rng.standard_normal(n)


def _complejo(rng, n):
    return rng.standard_normal(n) + 1j * rng.standard_normal(n)


@pytest.mark.parametrize("n, m", LONGITUDES)
@pytest.mark.parametrize("generar", [_real, _complejo])
@pytest.mark.parametrize("convolucionar", [convolucion_directa, convolucion_fft])
def test_coincide_con_numpy_y_longitud(convolucionar, generar, n, m):
    rng = np.random.default_rng(1234 + n * 100 + m)
    x, h = generar(rng, n), generar(rng, m)
    y = convolucionar(x, h)
    assert y.shape == (n + m - 1,)
    np.testing.assert_allclose(y, np.convolve(x, h), atol=1e-10)


def test_resultado_real_si_entradas_reales_y_complejo_en_otro_caso():
    rng = np.random.default_rng(0)
    for f in (convolucion_directa, convolucion_fft):
        assert np.isrealobj(f(_real(rng, 8), _real(rng, 5)))
        assert np.iscomplexobj(f(_complejo(rng, 8), _real(rng, 5)))
        assert np.iscomplexobj(f(_real(rng, 8), _complejo(rng, 5)))


def test_enteros_se_aceptan():
    np.testing.assert_allclose(convolucion_directa([1, 2, 3], [0, 1]), [0, 1, 2, 3])
    np.testing.assert_allclose(convolucion_fft([1, 2, 3], [0, 1]), [0, 1, 2, 3])


@pytest.mark.parametrize("convolucionar", [convolucion_directa, convolucion_fft])
def test_impulso_desplazado_desplaza_la_senal(convolucionar):
    rng = np.random.default_rng(5)
    x = rng.standard_normal(20)
    d = 6
    delta = np.zeros(d + 1)
    delta[d] = 1.0
    y = convolucionar(x, delta)
    np.testing.assert_allclose(y[:d], 0, atol=1e-12)
    np.testing.assert_allclose(y[d : d + x.size], x, atol=1e-12)


@pytest.mark.parametrize("convolucionar", [convolucion_directa, convolucion_fft])
def test_conmutatividad(convolucionar):
    rng = np.random.default_rng(6)
    x, h = rng.standard_normal(33), rng.standard_normal(9)
    np.testing.assert_allclose(convolucionar(x, h), convolucionar(h, x), atol=1e-10)


def test_directa_y_fft_coinciden():
    rng = np.random.default_rng(7)
    x, h = rng.standard_normal(300), rng.standard_normal(101)
    np.testing.assert_allclose(convolucion_directa(x, h), convolucion_fft(x, h), atol=1e-9)


@pytest.mark.parametrize("n", [1, 2, 4, 8, 64, 256, 3, 5, 12, 30])
def test_fft_radix2_coincide_con_numpy(n):
    rng = np.random.default_rng(n)
    x = _complejo(rng, n)
    np.testing.assert_allclose(fft_radix2(x), np.fft.fft(x), atol=1e-9)
    np.testing.assert_allclose(fft_radix2(x.real), np.fft.fft(x.real), atol=1e-9)


@pytest.mark.parametrize("n", [1, 8, 128, 6])
def test_ifft_es_inversa_de_fft(n):
    rng = np.random.default_rng(100 + n)
    x = _complejo(rng, n)
    np.testing.assert_allclose(ifft_radix2(fft_radix2(x)), x, atol=1e-10)
    np.testing.assert_allclose(ifft_radix2(x), np.fft.ifft(x), atol=1e-10)


def test_circular_sin_rellenar_coincide_con_producto_de_espectros():
    rng = np.random.default_rng(8)
    x, h = rng.standard_normal(64), rng.standard_normal(24)
    circular = convolucion_fft(x, h, rellenar=False)
    esperado = np.fft.ifft(np.fft.fft(x) * np.fft.fft(h, x.size)).real
    assert circular.shape == (64,)
    np.testing.assert_allclose(circular, esperado, atol=1e-10)

    lineal = convolucion_fft(x, h)
    assert lineal.shape == (64 + 24 - 1,)
    assert not np.allclose(circular, lineal[:64])


def test_circular_es_lineal_plegada_modulo_n():
    rng = np.random.default_rng(9)
    x, h = rng.standard_normal(32), rng.standard_normal(10)
    lineal = convolucion_directa(x, h)
    plegada = lineal[:32].copy()
    plegada[: lineal.size - 32] += lineal[32:]
    np.testing.assert_allclose(convolucion_fft(x, h, rellenar=False), plegada, atol=1e-10)


def test_circular_coincide_con_lineal_si_la_cola_es_nula():
    x = np.zeros(32)
    x[:10] = np.arange(1, 11)
    h = np.array([1.0, 0.5, 0.25])
    lineal = convolucion_directa(x, h)
    np.testing.assert_allclose(convolucion_fft(x, h, rellenar=False), lineal[:32], atol=1e-12)


@pytest.mark.parametrize("convolucionar", [convolucion_directa, convolucion_fft])
def test_validacion_de_entradas(convolucionar):
    ok = np.ones(4)
    with pytest.raises(ValueError):
        convolucionar([], ok)
    with pytest.raises(ValueError):
        convolucionar(ok, np.ones((2, 2)))
    with pytest.raises(ValueError):
        convolucionar([1.0, np.nan], ok)
    with pytest.raises(ValueError):
        convolucionar(ok, [np.inf])
    with pytest.raises(TypeError):
        convolucionar(["a", "b"], ok)
    with pytest.raises(ValueError):
        convolucionar(5.0, ok)


def test_validacion_fft_radix2():
    with pytest.raises(ValueError):
        fft_radix2([])
    with pytest.raises(ValueError):
        ifft_radix2(np.ones((2, 2)))
