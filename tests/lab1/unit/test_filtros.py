import numpy as np
import pytest
from scipy import signal

from psi_lab.lab1.filtros import (
    filtrar,
    fir_pasaaltos,
    fir_pasabajos,
    fir_pasabanda,
    fir_rechazabanda,
    respuesta_frecuencia,
    ventana,
)

FS = 1000.0
N_COEF = 101
# Ancho de transición teórico de la ventana de Hamming: ~3.3 * fs / N.
ANCHO_HAMMING = 3.3 * FS / N_COEF


def _db(H):
    return 20 * np.log10(np.maximum(np.abs(H), 1e-300))


def _ganancia(h, f):
    """Evalúa |H(f)| directamente a partir de la definición de H(f)."""
    m = np.arange(len(h))
    return abs(np.sum(h * np.exp(-2j * np.pi * f * m / FS)))


# ---------------------------------------------------------------- ventanas


@pytest.mark.parametrize("n", [2, 3, 10, 51])
def test_ventanas_coinciden_con_numpy(n):
    np.testing.assert_allclose(ventana("hamming", n), np.hamming(n), atol=1e-12)
    np.testing.assert_allclose(ventana("hann", n), np.hanning(n), atol=1e-12)
    np.testing.assert_allclose(ventana("blackman", n), np.blackman(n), atol=1e-12)
    np.testing.assert_array_equal(ventana("rect", n), np.ones(n))
    np.testing.assert_array_equal(ventana("rectangular", n), np.ones(n))


@pytest.mark.parametrize(
    ("alias", "nombre"),
    [("hanning", "hann"), ("boxcar", "rect"), ("rectangular", "rect"), ("HAMMING", "hamming")],
)
def test_alias_de_ventana_equivalen(alias, nombre):
    np.testing.assert_array_equal(ventana(alias, 31), ventana(nombre, 31))
    np.testing.assert_array_equal(
        fir_pasabajos(100, FS, 31, alias), fir_pasabajos(100, FS, 31, nombre)
    )


def test_n_coef_flotante_con_valor_entero_equivale_al_entero():
    np.testing.assert_array_equal(fir_pasabajos(100, FS, 21.0), fir_pasabajos(100, FS, 21))
    np.testing.assert_array_equal(fir_pasaaltos(100, FS, np.float64(21)), fir_pasaaltos(100, FS, 21))
    for invalido in (10.5, float("nan"), float("inf"), True):
        with pytest.raises(TypeError):
            fir_pasabajos(100, FS, invalido)


def test_ventana_de_una_muestra_y_errores():
    for nombre in ("rect", "hamming", "hann", "blackman"):
        np.testing.assert_array_equal(ventana(nombre, 1), [1.0])
    with pytest.raises(ValueError):
        ventana("kaiser", 5)
    with pytest.raises(ValueError):
        ventana("hamming", 0)


# ---------------------------------------------------------------- pasabajos


@pytest.mark.parametrize(
    "nombre, referencia", [("hamming", "hamming"), ("hann", "hann"), ("rect", "boxcar")]
)
def test_pasabajos_coincide_con_firwin(nombre, referencia):
    h = fir_pasabajos(100, FS, N_COEF, nombre)
    esperado = signal.firwin(N_COEF, 100, window=referencia, fs=FS)
    np.testing.assert_allclose(h, esperado, atol=1e-12)


def test_pasabajos_con_longitud_par_coincide_con_firwin():
    h = fir_pasabajos(120, FS, 64)
    np.testing.assert_allclose(h, signal.firwin(64, 120, window="hamming", fs=FS), atol=1e-12)


@pytest.mark.parametrize("n_coef", [1, 2, 31, 101])
def test_ganancia_en_continua_unitaria(n_coef):
    assert np.sum(fir_pasabajos(100, FS, n_coef)) == pytest.approx(1.0, abs=1e-12)


def test_coeficientes_simetricos_fase_lineal():
    disenos = [
        fir_pasabajos(100, FS, N_COEF),
        fir_pasaaltos(100, FS, N_COEF),
        fir_pasabanda(150, 300, FS, N_COEF),
        fir_rechazabanda(150, 300, FS, N_COEF),
    ]
    for h in disenos:
        assert h.shape == (N_COEF,)
        np.testing.assert_allclose(h, h[::-1], atol=1e-14)


def test_pasabajos_banda_de_paso_y_de_rechazo():
    fc = 100
    h = fir_pasabajos(fc, FS, N_COEF)
    for f in np.linspace(0, fc - ANCHO_HAMMING, 25):
        assert abs(_ganancia(h, f) - 1) < 0.01
    for f in np.linspace(fc + ANCHO_HAMMING, FS / 2, 200):
        assert _db(_ganancia(h, f)) < -40


def test_pasabajos_ganancia_de_6_db_en_fc():
    # La sinc enventanada tiene |H(fc)| ~ 0.5 por simetría de la transición.
    h = fir_pasabajos(100, FS, N_COEF)
    assert _ganancia(h, 100) == pytest.approx(0.5, abs=0.02)


# ---------------------------------------------------------------- otros tipos


def test_pasaaltos():
    h = fir_pasaaltos(100, FS, N_COEF)
    assert abs(np.sum(h)) < 1e-12
    assert _ganancia(h, FS / 2) == pytest.approx(1.0, abs=0.01)
    assert _ganancia(h, 0.0) < 1e-12
    assert _db(_ganancia(h, 100 - ANCHO_HAMMING)) < -40
    assert _ganancia(h, 100 + ANCHO_HAMMING) == pytest.approx(1.0, abs=0.01)


def test_pasabanda():
    f1, f2 = 150, 300
    h = fir_pasabanda(f1, f2, FS, N_COEF)
    assert _ganancia(h, (f1 + f2) / 2) == pytest.approx(1.0, abs=0.01)
    assert _db(_ganancia(h, 0.0)) < -40
    assert _db(_ganancia(h, FS / 2)) < -40
    assert _db(_ganancia(h, f1 - ANCHO_HAMMING)) < -40
    assert _db(_ganancia(h, f2 + ANCHO_HAMMING)) < -40


def test_rechazabanda():
    # Banda de 150 Hz de ancho (>> 33 Hz de transición) y N = 201 coeficientes:
    # |H(centro)| = |1 - pasabanda(centro)| es el rizado de la banda de paso
    # del pasabanda (~0.002 para Hamming), es decir, < -40 dB.
    f1, f2, n_coef = 150, 300, 201
    h = fir_rechazabanda(f1, f2, FS, n_coef)
    assert _db(_ganancia(h, (f1 + f2) / 2)) < -40
    assert _ganancia(h, 0.0) == pytest.approx(1.0, abs=0.01)
    assert _ganancia(h, FS / 2) == pytest.approx(1.0, abs=0.01)


def test_longitud_par_rechazada_en_pasaaltos_y_rechazabanda():
    with pytest.raises(ValueError):
        fir_pasaaltos(100, FS, 100)
    with pytest.raises(ValueError):
        fir_rechazabanda(150, 300, FS, 100)


@pytest.mark.parametrize("fc", [0, -5, 500, 600, np.nan, np.inf])
def test_frecuencia_de_corte_invalida(fc):
    with pytest.raises(ValueError):
        fir_pasabajos(fc, FS, 31)
    with pytest.raises(ValueError):
        fir_pasaaltos(fc, FS, 31)


def test_parametros_invalidos():
    with pytest.raises(ValueError):
        fir_pasabajos(100, 0, 31)
    with pytest.raises(ValueError):
        fir_pasabajos(100, FS, 0)
    with pytest.raises(TypeError):
        fir_pasabajos(100, FS, 10.5)
    with pytest.raises(ValueError):
        fir_pasabajos(100, FS, 31, "kaiser")
    with pytest.raises(ValueError):
        fir_pasabanda(300, 150, FS, 31)
    with pytest.raises(ValueError):
        fir_pasabanda(150, 150, FS, 31)
    with pytest.raises(ValueError):
        fir_pasabanda(0, 150, FS, 31)
    with pytest.raises(ValueError):
        fir_rechazabanda(150, 600, FS, 31)


# ---------------------------------------------------------------- respuesta


def test_respuesta_frecuencia_coincide_con_freqz():
    h = fir_pasabanda(150, 300, FS, 63, "hann")
    f, H = respuesta_frecuencia(h, FS, n=512)
    assert f[0] == 0 and f[-1] == pytest.approx(FS / 2)
    assert np.iscomplexobj(H)
    _, esperado = signal.freqz(h, worN=f, fs=FS)
    np.testing.assert_allclose(H, esperado, atol=1e-12)


def test_respuesta_frecuencia_por_defecto_y_bloques():
    h = np.ones(5) / 5
    f, H = respuesta_frecuencia(h, 8000.0)
    assert f.shape == H.shape == (4096,)
    assert abs(H[0]) == pytest.approx(1.0)
    _, esperado = signal.freqz(h, worN=f, fs=8000.0)
    np.testing.assert_allclose(H, esperado, atol=1e-12)


def test_respuesta_frecuencia_validacion():
    with pytest.raises(ValueError):
        respuesta_frecuencia([], FS)
    with pytest.raises(ValueError):
        respuesta_frecuencia([1.0], -1)
    with pytest.raises(ValueError):
        respuesta_frecuencia([1.0], FS, n=1)


# ---------------------------------------------------------------- filtrar


def test_filtrar_conserva_longitud_y_coincide_con_same():
    rng = np.random.default_rng(3)
    x = rng.standard_normal(400)
    h = fir_pasabajos(100, FS, 51)
    y = filtrar(x, h)
    assert y.shape == x.shape
    np.testing.assert_allclose(y, np.convolve(x, h, "same"), atol=1e-10)


def test_filtrar_no_desplaza_un_pulso_simetrico():
    n = np.arange(500)
    pulso = np.exp(-0.5 * ((n - 250) / 15.0) ** 2)
    for n_coef in (51, 101):
        y = filtrar(pulso, fir_pasabajos(100, FS, n_coef))
        assert np.argmax(y) == np.argmax(pulso) == 250


def test_filtrar_metodos_coinciden():
    rng = np.random.default_rng(4)
    x = rng.standard_normal(300)
    for n_coef in (1, 8, 51):
        h = rng.standard_normal(n_coef)
        directa = filtrar(x, h, metodo="directa")
        np.testing.assert_allclose(filtrar(x, h, metodo="fft"), directa, atol=1e-9)
        np.testing.assert_allclose(filtrar(x, h), directa, atol=1e-9)


def test_filtrar_longitud_par_usa_retardo_entero_por_piso():
    x = np.zeros(20)
    x[10] = 1.0
    h = np.arange(1.0, 5.0)  # longitud 4 -> d = 1
    y = filtrar(x, h)
    np.testing.assert_allclose(y, np.convolve(x, h)[1:21])


def test_filtrar_validacion():
    with pytest.raises(ValueError):
        filtrar([], [1.0])
    with pytest.raises(ValueError):
        filtrar([1.0, 2.0], [1.0], metodo="otro")
