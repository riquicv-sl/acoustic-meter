"""Tests del núcleo DSP contra valores de referencia de IEC 61672-1 / IEC 61260-1."""
import numpy as np
import pytest

from acoustic_meter.core import (
    FrequencyWeighting, OctaveFilterBank, TimeWeighting, Calibration,
    SoundLevelMeter, LevelStatistics, band_center_frequencies,
    weighting_response_db, level_db,
)

FS = 48000

# Tabla IEC 61672-1 (dB) en frecuencias nominales
FREQS = np.array([31.5, 63, 125, 250, 500, 1000, 2000, 4000, 8000])
A_REF = np.array([-39.4, -26.2, -16.1, -8.6, -3.2, 0.0, 1.2, 1.0, -1.1])
C_REF = np.array([-3.0, -0.8, -0.2, 0.0, 0.0, 0.0, -0.2, -0.8, -3.0])


def tone(f, dur=2.0, amp=1.0, fs=FS):
    t = np.arange(int(fs * dur)) / fs
    return amp * np.sin(2 * np.pi * f * t)


def rms(x):
    return np.sqrt(np.mean(np.square(x)))


def test_analytic_weighting_matches_iec_table():
    # La tabla IEC está redondeada a 0.1 dB y dada en frecuencias nominales
    np.testing.assert_allclose(weighting_response_db(FREQS, "A"), A_REF, atol=0.15)
    np.testing.assert_allclose(weighting_response_db(FREQS, "C"), C_REF, atol=0.15)


@pytest.mark.parametrize("kind,ref", [("A", A_REF), ("C", C_REF)])
def test_digital_weighting_within_class1(kind, ref):
    w = FrequencyWeighting(kind, FS)
    resp = w.response_db(FREQS)
    # Margen propio (0,3 dB hasta 4 kHz, 1 dB por encima). La comparación con los límites de la
    # norma y el error <= 0,05 dB están en test_weighting_iec.py.
    tol = np.where(FREQS <= 4000, 0.3, 1.0)
    assert np.all(np.abs(resp - ref) <= tol), (resp - ref)


def test_weighting_streaming_equals_block():
    x = np.random.default_rng(0).standard_normal(10000)
    w1, w2 = FrequencyWeighting("A", FS), FrequencyWeighting("A", FS)
    full = w1.process(x)
    parts = np.concatenate([w2.process(x[i:i + 777]) for i in range(0, len(x), 777)])
    np.testing.assert_allclose(full, parts, atol=1e-12)


def test_center_frequencies_iec61260():
    exact, nominal = band_center_frequencies(3, 20, 20000)
    assert len(exact) == 31
    assert exact[list(nominal).index(1000)] == pytest.approx(1000.0)
    # Razón entre bandas contiguas = 10^(1/10)
    np.testing.assert_allclose(exact[1:] / exact[:-1], 10 ** 0.1, rtol=1e-9)
    _, nom_oct = band_center_frequencies(1, 31.5, 16000)
    assert list(nom_oct) == [31.5, 63, 125, 250, 500, 1000, 2000, 4000, 8000, 16000]


@pytest.mark.parametrize("fraction", [1, 3])
def test_octave_bank_tone_in_center_band(fraction):
    """Un tono a fm debe dar ~ el nivel del tono en su banda y mucho menos en vecinas."""
    bank = OctaveFilterBank(FS, fraction=fraction)
    i = int(np.argmin(np.abs(bank.nominal - 1000)))
    x = tone(bank.fm[i], dur=3.0, amp=np.sqrt(2))   # 1 Pa rms
    bank.process(x)
    lv = bank.leq_db()
    assert lv[i] == pytest.approx(94.0, abs=0.3)
    assert lv[i] - lv[i + 1] > 15 and lv[i] - lv[i - 1] > 15


def test_octave_bank_low_band_decimated_stage():
    """Banda de 63 Hz (etapa decimada) también debe medir bien."""
    bank = OctaveFilterBank(FS, fraction=1)
    i = int(np.argmin(np.abs(bank.nominal - 63)))
    assert bank.stage_of[i] > 0
    bank.process(tone(bank.fm[i], dur=6.0, amp=np.sqrt(2)))
    assert bank.leq_db()[i] == pytest.approx(94.0, abs=0.5)


def test_octave_bank_block_independent():
    """El resultado no debe depender del tamaño de bloque (estado + fase de decimación)."""
    x = tone(250, dur=3.0, amp=np.sqrt(2)) + 0.3 * np.random.default_rng(1).standard_normal(3 * FS)
    a, b = OctaveFilterBank(FS, 3), OctaveFilterBank(FS, 3)
    a.process(x)
    for k in range(0, len(x), 1001):
        b.process(x[k:k + 1001])
    np.testing.assert_allclose(a.leq_db(), b.leq_db(), atol=0.1)


def test_octave_bank_total_energy_white_noise():
    """La suma energética de todas las bandas 1/1 ~ potencia total en su rango."""
    bank = OctaveFilterBank(FS, fraction=1, f_min=31.5, f_max=16000)
    x = np.random.default_rng(2).standard_normal(FS * 10)
    bank.process(x)
    total = 10 * np.log10(np.sum(10 ** (bank.leq_db(1.0) / 10)))
    expected = 10 * np.log10(np.mean(x ** 2) * (bank.f2[-1] - bank.f1[0]) / (FS / 2))
    assert total == pytest.approx(expected, abs=0.5)


def test_calibration_94db():
    x = tone(1000, amp=0.1)
    cal = Calibration.from_calibrator(x, 94.0)
    assert level_db(np.mean(cal.to_pa(x) ** 2)) == pytest.approx(94.0, abs=1e-6)


def test_meter_leq_and_time_weighting_steady_tone():
    cal = Calibration.from_calibrator(tone(1000, amp=0.1), 94.0)
    for tw in ("F", "S", "I"):
        m = SoundLevelMeter(FS, "Z", tw, cal)
        out = m.process(tone(1000, dur=6.0, amp=0.1))
        assert out["L_inst"] == pytest.approx(94.0, abs=0.2), tw
        assert out["stats"]["Leq"] == pytest.approx(94.0, abs=0.05)


def test_time_weighting_time_constants():
    """Respuesta a escalón: Fast alcanza 63.2 % a 125 ms; Slow a 1 s."""
    for mode, tau in (("F", 0.125), ("S", 1.0)):
        tw = TimeWeighting(mode, FS)
        ms = tw.process(np.ones(int(FS * 3)))
        assert ms[int(tau * FS) - 1] == pytest.approx(1 - np.exp(-1), abs=0.005)


def test_a_weighting_level_of_1khz_tone_unchanged_and_500hz():
    cal = Calibration.from_calibrator(tone(1000, amp=0.1), 94.0)
    m = SoundLevelMeter(FS, "A", "F", cal)
    out = m.process(tone(500, dur=4.0, amp=0.1))
    assert out["stats"]["Leq"] == pytest.approx(94.0 - 3.2, abs=0.3)


def test_statistics_percentiles_and_leq():
    st = LevelStatistics(FS, dt=0.125)
    # niveles escalonados: 40..90 dB en 11 pasos de 1 s, mismo nº de muestras
    levels = np.arange(40, 91, 5.0)
    for L in levels:
        ms = np.full(FS, 20e-6 ** 2 * 10 ** (L / 10))
        p = np.sqrt(ms)
        st.update(p, ms)
    s = st.summary()
    assert s["Lmax"] == pytest.approx(90.0) and s["Lmin"] == pytest.approx(40.0)
    assert s["L10"] == pytest.approx(np.percentile(levels, 90), abs=0.6)
    assert s["L50"] == pytest.approx(65.0, abs=0.6)
    assert s["L90"] == pytest.approx(np.percentile(levels, 10), abs=0.6)
    assert s["L10"] > s["L50"] > s["L90"]
    expected = 10 * np.log10(np.mean(10 ** (levels / 10)))
    assert s["Leq"] == pytest.approx(expected, abs=0.01)
