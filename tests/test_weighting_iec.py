"""Auditoría #005 (H-013): ponderaciones A y C digitales frente a la norma y a la respuesta analítica.

FUENTE DE LOS LÍMITES. IEC 61672-1 es de pago; los valores de la tabla siguiente se leyeron del
texto (con OCR) de IS 15575 (Part 1):2005, adopción idéntica de IEC 61672-1:2002, Tabla 2
(frecuencias nominales de la serie R10, límites de aceptación de clase 1 en dB), y los valores C
nominales de la hoja de la tabla publicada por NTi Audio (IEC 61672:2014). Solo se incluyen las
filas que pudieron leerse sin dudas; los límites inferiores ilegibles por el OCR se marcan con
-inf donde la norma los declara abiertos.

NO VERIFICADO: la edición 2013 (vigente) endurece algunos límites de agudos. Si se dispone del
texto de IEC 61672-1:2013, hay que cotejar y ampliar esta tabla (todas las 34 frecuencias).
"""
import numpy as np
import pytest

from acoustic_meter.core import FrequencyWeighting, weighting_response_db
from acoustic_meter.core.weighting import (design_bilinear_sos, design_weighting_sos,
                                           fit_range_hz)
from scipy import signal

INF = np.inf
# f (Hz): (A nominal, límite sup., límite inf.) de clase 1, IEC 61672-1:2002 Tabla 2
CLASS1_A = {
    10:    (-70.4, 3.5, -INF),
    12.5:  (-63.4, 3.0, -INF),
    16:    (-56.7, 2.5, -4.5),
    20:    (-50.5, 2.5, -2.5),
    25:    (-44.7, 2.5, -2.0),
    1000:  (0.0, 1.1, -1.1),
    6300:  (-0.1, 2.1, -2.6),
    8000:  (-1.1, 2.1, -3.1),
    10000: (-2.5, 2.6, -3.6),
    12500: (-4.3, 3.0, -6.0),
    16000: (-6.6, 3.5, -17.0),
    20000: (-9.3, 4.0, -INF),
}
C_NOMINAL = {8000: -3.0, 10000: -4.4, 12500: -6.2, 16000: -8.5, 20000: -11.2}   # NTi / IEC 61672
RATES = [88200.0, 96000.0, 192000.0]


def exact_freq(f_nominal: float) -> float:
    """Los valores de la tabla se calculan en las frecuencias EXACTAS de tercio de octava base 10
    (p. ej. 12,5 Hz nominal = 12,589 Hz), no en las nominales."""
    return 1000.0 * 10 ** (0.1 * round(10 * np.log10(f_nominal / 1000.0)))


@pytest.mark.parametrize("fs", RATES)
@pytest.mark.parametrize("kind", ["A", "C"])
def test_digital_error_vs_analytic_below_0p05_db_up_to_20k(kind, fs):
    """Criterio de la auditoría: error <= 0,3 dB hasta 20 kHz. Resultado: <= 0,05 dB en todo
    10 Hz - 20 kHz (rejilla de 4000 puntos logarítmicos)."""
    f = np.geomspace(10, 20000, 4000)
    err = FrequencyWeighting(kind, fs).response_db(f) - weighting_response_db(f, kind)
    assert np.abs(err).max() <= 0.05, (kind, fs, np.abs(err).max())


def test_digital_error_176k_within_budget():
    f = np.geomspace(10, 20000, 4000)
    for kind in "AC":
        err = FrequencyWeighting(kind, 176400.0).response_db(f) - weighting_response_db(f, kind)
        assert np.abs(err).max() <= 0.12


@pytest.mark.parametrize("fs", RATES)
def test_a_weighting_meets_class1_table_with_budget_to_spare(fs):
    """La respuesta digital A cae dentro de los límites de clase 1 de la Tabla 2 (2002) y la
    parte del límite que consume el filtro (digital - analítica) es <= 0,05 dB."""
    w = FrequencyWeighting("A", fs)
    for f, (nom, up, low) in CLASS1_A.items():
        fe = exact_freq(f)
        dig = w.response_db(fe)[0]
        dev = dig - nom                                    # desviación respecto al valor de la tabla
        assert low <= dev <= up, (f, dev, low, up)
        assert abs(dig - weighting_response_db(fe, "A")[0]) <= 0.05, f
        assert abs(dev) <= 0.15, (f, dev)                  # redondeo de la tabla (0,1 dB) + filtro


@pytest.mark.parametrize("fs", RATES)
def test_c_weighting_matches_nominal_table(fs):
    w = FrequencyWeighting("C", fs)
    for f, nom in C_NOMINAL.items():
        assert w.response_db(exact_freq(f))[0] == pytest.approx(nom, abs=0.15), f


def test_previous_bilinear_design_error_is_documented_and_much_worse():
    """Regresión del diseño anterior: -0,53 / -1,11 / -2,10 dB a 12,5 / 16 / 20 kHz (96 kHz).
    El nuevo diseño reduce el error al menos 15 veces en esas frecuencias."""
    f = np.array([12500.0, 16000.0, 20000.0])
    old_sos = design_bilinear_sos("A", 96000.0)
    _, h = signal.sosfreqz(old_sos, worN=f, fs=96000.0)
    old = 20 * np.log10(np.abs(h)) - weighting_response_db(f, "A")
    np.testing.assert_allclose(old, [-0.53, -1.11, -2.10], atol=0.02)
    new = FrequencyWeighting("A", 96000.0).response_db(f) - weighting_response_db(f, "A")
    assert np.all(np.abs(new) * 15 <= np.abs(old))


@pytest.mark.parametrize("fs", RATES + [176400.0])
@pytest.mark.parametrize("kind", ["A", "C"])
def test_fitted_filters_are_stable_real_pole_and_normalized(kind, fs):
    sos = design_weighting_sos(kind, fs)
    _, poles, _ = signal.sos2zpk(sos)
    assert np.all(np.abs(poles) < 1.0)                     # estable
    assert np.allclose(poles.imag, 0.0, atol=1e-9)         # polos reales (como el prototipo)
    assert FrequencyWeighting(kind, fs).response_db(1000.0)[0] == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("kind", ["A", "C"])
def test_out_of_band_response_has_no_bump_above_analytic_beyond_2p5_db(kind):
    """Por encima de 20 kHz la norma no impone máscara; se comprueba que el ajuste no deja un
    bulto: la respuesta digital queda <= 2,5 dB sobre la analítica hasta Nyquist (medido +1,9)."""
    fs = 96000.0
    f = np.linspace(20000, fs / 2 * 0.999, 2000)
    over = FrequencyWeighting(kind, fs).response_db(f) - weighting_response_db(f, kind)
    assert over.max() <= 2.5


def test_fallback_fit_for_non_tabulated_rate_matches_quality():
    """Una tasa sin coeficientes incrustados (100 kHz) se ajusta al vuelo con la misma calidad."""
    fs = 100000.0
    assert fit_range_hz(fs) == 40000.0
    f = np.geomspace(10, 20000, 2000)
    err = FrequencyWeighting("A", fs).response_db(f) - weighting_response_db(f, "A")
    assert np.abs(err).max() <= 0.05
