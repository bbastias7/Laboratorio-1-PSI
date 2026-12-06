from fractions import Fraction

import numpy as np
import pytest

from psi_lab.lab1.dft import dft, dft2d, espectro, idft, idft2d


@pytest.fixture(
    params=[
        pytest.param([2, 2, 2, 2], id="real-constante"),
        pytest.param([0, 2, -1, 3, -2], id="real-impar"),
        pytest.param([1 + 2j, -3j, -2 + 1j, 4], id="compleja-par"),
        pytest.param([2 - 3j], id="una-muestra"),
    ],
)
def senal(request):
    return request.param


def test_dft_coincide_con_fft(senal):
    X = dft(senal)

    assert isinstance(X, np.ndarray)
    assert np.iscomplexobj(X)
    np.testing.assert_allclose(X, np.fft.fft(senal), rtol=1e-12, atol=1e-12)


def test_idft_reconstruye_la_senal(senal):
    reconstruida = idft(dft(senal))

    assert isinstance(reconstruida, np.ndarray)
    assert np.iscomplexobj(reconstruida)
    np.testing.assert_allclose(reconstruida, senal, rtol=1e-12, atol=1e-12)


def test_idft_coincide_con_ifft_para_coeficientes_reales():
    X = [2, 3, -1, 0]

    np.testing.assert_allclose(idft(X), np.fft.ifft(X), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("x", [[1, -2, 3, 0], [1, -2, 3, 0, 2]])
def test_dft_tiene_simetria_hermitica_para_senales_reales(x):
    X = dft(x)
    k = np.arange(len(x))

    np.testing.assert_allclose(X[(-k) % len(x)], X.conj(), rtol=1e-12, atol=1e-12)


def test_dft_cumple_la_identidad_de_parseval(senal):
    energia_temporal = np.sum(np.abs(senal) ** 2)
    energia_espectral = np.sum(np.abs(dft(senal)) ** 2) / len(senal)

    np.testing.assert_allclose(energia_espectral, energia_temporal, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("transformada", [dft, idft])
@pytest.mark.parametrize(
    ("entrada", "error"),
    [
        pytest.param([], ValueError, id="vacia"),
        pytest.param(2, ValueError, id="escalar"),
        pytest.param([[1, 2]], ValueError, id="bidimensional"),
        pytest.param(["1", "2"], TypeError, id="texto"),
        pytest.param([np.nan], ValueError, id="nan"),
        pytest.param([complex(1, np.inf)], ValueError, id="infinito"),
    ],
)
def test_transformadas_rechazan_entradas_invalidas(transformada, entrada, error):
    with pytest.raises(error):
        transformada(entrada)


@pytest.fixture(
    params=[
        pytest.param([[1, 2], [-3, 4]], id="cuadrada-real"),
        pytest.param([[1, -2], [3, 0], [4, -5]], id="rectangular-real"),
        pytest.param([[1 + 2j, -3j, 4], [-2, 1j, 3 - 1j]], id="rectangular-compleja"),
        pytest.param([[1, -2, 3]], id="una-fila"),
        pytest.param([[1j], [2 - 1j], [3]], id="una-columna"),
        pytest.param([[2 - 3j]], id="un-elemento"),
    ],
)
def matriz(request):
    return np.asarray(request.param)


def test_dft2d_coincide_con_fft2(matriz):
    F = dft2d(matriz)

    assert isinstance(F, np.ndarray)
    assert np.iscomplexobj(F)
    assert F.shape == matriz.shape
    np.testing.assert_allclose(F, np.fft.fft2(matriz), rtol=1e-12, atol=1e-12)


def test_idft2d_coincide_con_ifft2(matriz):
    imagen = idft2d(matriz)

    assert isinstance(imagen, np.ndarray)
    assert np.iscomplexobj(imagen)
    assert imagen.shape == matriz.shape
    np.testing.assert_allclose(imagen, np.fft.ifft2(matriz), rtol=1e-12, atol=1e-12)


def test_idft2d_reconstruye_la_matriz(matriz):
    np.testing.assert_allclose(idft2d(dft2d(matriz)), matriz, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("transformada", [dft2d, idft2d])
@pytest.mark.parametrize(
    ("entrada", "error"),
    [
        pytest.param(2, ValueError, id="escalar"),
        pytest.param([1, 2], ValueError, id="vector"),
        pytest.param([[[1, 2]]], ValueError, id="tridimensional"),
        pytest.param(np.empty((0, 2)), ValueError, id="sin-filas"),
        pytest.param(np.empty((2, 0)), ValueError, id="sin-columnas"),
        pytest.param([["1", "2"]], TypeError, id="texto"),
        pytest.param([[np.nan]], ValueError, id="nan"),
        pytest.param([[complex(1, np.inf)]], ValueError, id="infinito"),
    ],
)
def test_transformadas_2d_rechazan_entradas_invalidas(transformada, entrada, error):
    with pytest.raises(error):
        transformada(entrada)


def test_espectro_mide_frecuencia_y_amplitud_de_un_tono():
    fs = 100
    t = np.arange(20) / fs
    x = 3 * np.cos(2 * np.pi * 15 * t + 0.3)

    freqs, amp = espectro(x, fs)

    pico = np.argmax(amp)
    assert freqs[pico] == pytest.approx(15, abs=1e-12)
    esperada = np.zeros(11)
    esperada[3] = 3
    np.testing.assert_allclose(amp, esperada, rtol=1e-12, atol=1e-12)


def test_espectro_mide_dos_tonos_para_longitud_impar():
    fs = 25
    t = np.arange(25) / fs
    x = 3 * np.cos(2 * np.pi * 5 * t) + 2 * np.sin(2 * np.pi * 12 * t)

    freqs, amp = espectro(x, fs)

    esperada = np.zeros(13)
    esperada[[5, 12]] = [3, 2]
    np.testing.assert_allclose(freqs, np.arange(13), rtol=0, atol=1e-12)
    np.testing.assert_allclose(amp, esperada, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("ventana", ["rect", "hann", "hamming"])
def test_espectro_normaliza_dc_por_la_suma_de_la_ventana_original(ventana):
    freqs, amp = espectro(np.full(7, 3), 21, ventana=ventana, nfft=14)

    assert freqs[0] == 0
    assert amp[0] == pytest.approx(3, rel=1e-12, abs=1e-12)


def test_espectro_no_duplica_dc_ni_nyquist():
    x = 3 + 2 * (-1) ** np.arange(8)

    freqs, amp = espectro(x, 24)

    assert freqs[-1] == 12
    np.testing.assert_allclose(amp, [3, 0, 0, 0, 2], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("fs", [Fraction(63, 2), 10**20, np.finfo(float).max])
def test_espectro_calcula_la_rejilla_para_escalares_reales(fs):
    freqs, _ = espectro([3, 1, 3, 1], fs)

    np.testing.assert_array_equal(freqs, [0, float(fs) / 4, float(fs) / 2])


@pytest.mark.parametrize(
    ("ventana", "referencia"),
    [("rect", np.ones), ("hann", np.hanning), ("hamming", np.hamming)],
)
@pytest.mark.parametrize(
    ("cantidad", "nfft"),
    [(7, None), (8, None), (7, 10), (8, 11), (7, 11), (8, 12)],
)
def test_espectro_coincide_con_rfft(cantidad, nfft, ventana, referencia):
    fs = 31.5
    x = np.array([2, -1, 3, 0, -2, 5, 1, -4])[:cantidad]
    w = referencia(cantidad)
    longitud_dft = cantidad if nfft is None else nfft

    freqs, amp = espectro(x, fs, ventana=ventana, nfft=nfft)

    esperada = np.abs(np.fft.rfft(x * w, n=longitud_dft)) / w.sum()
    if longitud_dft % 2 == 0:
        esperada[1:-1] *= 2
    else:
        esperada[1:] *= 2

    assert isinstance(freqs, np.ndarray)
    assert isinstance(amp, np.ndarray)
    assert freqs.shape == amp.shape == (longitud_dft // 2 + 1,)
    # Comparamos el mismo espectro enventanado. La tolerancia cubre el
    # redondeo de la suma directa y de la FFT en estas señales pequeñas.
    np.testing.assert_allclose(amp, esperada, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        freqs, np.fft.rfftfreq(longitud_dft, d=1 / fs), rtol=1e-12, atol=1e-12
    )


@pytest.mark.parametrize("ventana", ["rect", "hann", "hamming"])
def test_espectro_equivale_con_nfft_igual_a_la_cantidad_de_muestras(ventana):
    x = [3, 1, -2, -1, 5]

    freqs, amp = espectro(x, np.float64(50), ventana)
    freqs_explicitas, amp_explicita = espectro(x, 50, ventana, np.int64(len(x)))

    np.testing.assert_array_equal(freqs, freqs_explicitas)
    np.testing.assert_array_equal(amp, amp_explicita)


def test_espectro_conserva_amplitud_del_tono_en_el_bin_al_rellenar():
    # Cuatro ciclos completos en la ventana rectangular y un múltiplo
    # entero de N para que 8 Hz esté en las dos rejillas, lejos de DC y Nyquist.
    fs = 32
    x = 3 * np.cos(2 * np.pi * 8 * np.arange(16) / fs)

    for longitud_dft, bin_tono in [(16, 4), (48, 12)]:
        freqs, amp = espectro(x, fs, nfft=longitud_dft)

        assert freqs[bin_tono] == pytest.approx(8, abs=1e-12)
        assert amp[bin_tono] == pytest.approx(3, rel=1e-12, abs=1e-12)


@pytest.mark.parametrize("ventana", ["rect", "hann", "hamming"])
def test_espectro_de_una_muestra(ventana):
    freqs, amp = espectro([-3], 8, ventana)

    np.testing.assert_array_equal(freqs, [0])
    np.testing.assert_array_equal(amp, [3])


@pytest.mark.parametrize("ventana", ["rect", "hamming"])
def test_espectro_de_dos_muestras(ventana):
    freqs, amp = espectro([5, 1], 8, ventana)

    np.testing.assert_array_equal(freqs, [0, 4])
    np.testing.assert_allclose(amp, [3, 2], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("nfft", [None, 5])
def test_espectro_rechaza_hann_de_dos_muestras(nfft):
    with pytest.raises(ValueError, match="suma"):
        espectro([5, 1], 8, "hann", nfft)


@pytest.mark.parametrize(
    ("x", "error"),
    [
        ([], ValueError),
        (1, ValueError),
        ([[1, 2]], ValueError),
        (["1", "2"], TypeError),
        ([1 + 2j], TypeError),
        ([1 + 0j], TypeError),
        ([np.nan], ValueError),
        ([np.inf], ValueError),
    ],
)
def test_espectro_rechaza_senales_invalidas(x, error):
    with pytest.raises(error, match="x debe"):
        espectro(x, 20)


@pytest.mark.parametrize(
    ("fs", "error"),
    [
        (0, ValueError),
        (-1, ValueError),
        (np.inf, ValueError),
        (np.nan, ValueError),
        ("20", TypeError),
        (20 + 0j, TypeError),
        (True, TypeError),
        (np.bool_(True), TypeError),
        ([20], TypeError),
        (np.array(20), TypeError),
    ],
)
def test_espectro_rechaza_frecuencias_de_muestreo_invalidas(fs, error):
    with pytest.raises(error, match="fs debe"):
        espectro([1, 2], fs)


@pytest.mark.parametrize(
    ("ventana", "error"),
    [
        ("triangular", ValueError),
        ("blackman", ValueError),
        ("hanning", ValueError),
        ("Hann", ValueError),
        (" rect ", ValueError),
        (None, TypeError),
    ],
)
def test_espectro_rechaza_ventanas_fuera_de_la_interfaz(ventana, error):
    with pytest.raises(error, match="ventana debe"):
        espectro([1, 2, 3], 20, ventana)


@pytest.mark.parametrize(
    ("nfft", "error"),
    [
        (0, ValueError),
        (-1, ValueError),
        (2, ValueError),
        (True, TypeError),
        (np.bool_(True), TypeError),
        (3.0, TypeError),
        (3.5, TypeError),
        ("3", TypeError),
        (np.timedelta64(3, "D"), TypeError),
    ],
)
def test_espectro_rechaza_longitudes_invalidas(nfft, error):
    with pytest.raises(error, match="nfft debe"):
        espectro([1, 2, 3], 20, nfft=nfft)


def test_espectro_preserva_el_arreglo_de_entrada():
    x = np.arange(10, dtype=float)[::2]
    original = x.copy()
    x.flags.writeable = False

    espectro(x, 20, ventana="hamming", nfft=8)

    np.testing.assert_array_equal(x, original)
