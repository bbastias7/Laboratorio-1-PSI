import numpy as np
import pytest

from psi_lab.lab1.dft import dft, idft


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
