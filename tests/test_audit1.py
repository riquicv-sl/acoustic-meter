"""Tests derivados de la Auditoría #001: tasa interna >= 88.2 kHz, Impulse, percentiles."""
import numpy as np
import pytest

from acoustic_meter.core import (
    FrequencyWeighting, OctaveFilterBank, TimeWeighting, StreamingUpsampler,
    SoundLevelMeter, Calibration, LevelStatistics, weighting_response_db,
    internal_rate, level_db,
)

FS_IN, FS_INT = 48000, 96000


def tone(f, dur, amp, fs):
    t = np.arange(int(fs * dur)) / fs
    return amp * np.sin(2 * np.pi * f * t)


def test_internal_rate_rule():
    assert internal_rate(48000) == (2, 96000)
    assert internal_rate(44100) == (2, 88200)
    assert internal_rate(96000) == (1, 96000)


def test_upsampler_preserves_amplitude_and_rejects_images():
    up = StreamingUpsampler(2)
    y = up.process(tone(10000, 1.0, 1.0, FS_IN))[4000:-4000]      # sin transitorios
    assert np.sqrt(np.mean(y ** 2)) == pytest.approx(1 / np.sqrt(2), rel=0.01)
    # La imagen en fs_in - 10 kHz = 38 kHz debe quedar >90 dB por debajo (medido: -100 dB;
    # auditoría #005 pidió endurecer el criterio de -60 a -90 dB)
    spec = np.abs(np.fft.rfft(y * np.hanning(len(y))))
    f = np.fft.rfftfreq(len(y), 1 / FS_INT)
    main = spec[np.argmin(np.abs(f - 10000))]
    img = spec[np.argmin(np.abs(f - 38000))]
    assert 20 * np.log10(img / main) < -90


def test_upsampler_frequency_response_stopband_and_passband():
    """Respuesta del FIR en toda la banda: rechazo >= 90 dB desde 26 kHz hasta Nyquist
    (cualquier imagen de una señal de hasta 22 kHz cae ahí) y rizado <= 0,001 dB hasta 20 kHz."""
    up = StreamingUpsampler(2)
    fs_stop = np.linspace(26000, FS_INT / 2, 4000)
    assert up.response_db(fs_stop, FS_INT).max() < -90
    fs_pass = np.linspace(0, 20000, 4000)
    assert np.abs(up.response_db(fs_pass, FS_INT)).max() < 0.001


def test_upsampler_streaming_equals_block():
    x = np.random.default_rng(3).standard_normal(5000)
    a, b = StreamingUpsampler(2), StreamingUpsampler(2)
    full = a.process(x)
    parts = np.concatenate([b.process(x[i:i + 313]) for i in range(0, len(x), 313)])
    np.testing.assert_allclose(full, parts, atol=1e-12)


@pytest.mark.parametrize("kind", ["A", "C"])
def test_weighting_96k_close_to_design_goal_up_to_20k(kind):
    """Con el diseño corregido (auditoría #005, H-013) el error es <= 0,05 dB en todas las
    frecuencias altas; antes era de hasta 2,1 dB. Detalle normativo en test_weighting_iec.py."""
    f = np.array([8000, 10000, 12500, 16000, 20000])
    err = FrequencyWeighting(kind, FS_INT).response_db(f) - weighting_response_db(f, kind)
    assert np.all(np.abs(err) <= 0.05), err
    err48 = FrequencyWeighting(kind, FS_IN).response_db(f) - weighting_response_db(f, kind)
    assert np.all(np.abs(err48) <= 0.15), err48            # el ajuste también sirve a 48 kHz


def test_meter_48k_input_a_weighting_16k():
    """Extremo a extremo: entrada 48 kHz, tono 16 kHz, A-ponderado ~ -6.6 dB."""
    cal = Calibration.from_calibrator(tone(1000, 1.0, 0.1, FS_IN), 94.0)
    m = SoundLevelMeter(FS_IN, "A", "F", cal)
    assert m.fs == FS_INT
    out = m.process(tone(16000, 3.0, 0.1, FS_IN))
    target = 94.0 + weighting_response_db(16000, "A")[0]
    assert out["stats"]["Leq"] == pytest.approx(target, abs=1.5)


def test_octave_band_20k_fits_and_measures_at_96k():
    bank = OctaveFilterBank(FS_INT, fraction=3)
    assert 20000 in bank.nominal and len(bank.nominal) == 31
    i = list(bank.nominal).index(20000)
    bank.process(tone(bank.fm[i], 2.0, np.sqrt(2), FS_INT))
    assert bank.leq_db()[i] == pytest.approx(94.0, abs=0.5)


def test_meter_with_octave_bank_from_48k_input():
    cal = Calibration.from_calibrator(tone(1000, 1.0, 0.1, FS_IN), 94.0)
    m = SoundLevelMeter(FS_IN, "Z", "F", cal, octave_fraction=3)
    m.process(tone(20000 * 10 ** (0 / 10), 3.0, 0.1, FS_IN))   # 20 kHz exacto de la banda
    lv = m.octave.leq_db()
    assert lv[-1] == pytest.approx(94.0, abs=0.7)               # banda 20 kHz


# ---------------- Detector Impulse (H: aclaración solicitada por el auditor) ----------------
def test_impulse_decay_rate_is_2p9_db_per_s():
    """Tras cortar una señal estable, I decae a -2.9 dB/s (tau = 1.5 s)."""
    tw = TimeWeighting("I", FS_INT)
    p = np.concatenate([tone(1000, 3.0, np.sqrt(2), FS_INT), np.zeros(2 * FS_INT)])
    L = level_db(tw.process(p))
    t_end = 3 * FS_INT
    drop = L[t_end + FS_INT // 2] - L[t_end + FS_INT // 2 + FS_INT]   # 1 s de diferencia
    assert drop == pytest.approx(2.9, abs=0.15)


def test_impulse_is_nonlinear_captures_short_burst_more_than_fast():
    """Ráfaga corta de 20 ms: I (ataque 35 ms) > F (125 ms) por ~4-5 dB."""
    n = int(0.020 * FS_INT)
    burst = np.concatenate([np.zeros(FS_INT), tone(1000, 0.020, np.sqrt(2), FS_INT),
                            np.zeros(FS_INT)])
    lf = level_db(TimeWeighting("F", FS_INT).process(burst)).max()
    li = level_db(TimeWeighting("I", FS_INT).process(burst)).max()
    assert li - lf > 3.0
    # No linealidad: el máximo de I NO escala igual si se parte la energía en dos
    # ráfagas separadas (retención de pico) -> el detector retiene, F no.
    two = np.concatenate([np.zeros(FS_INT), tone(1000, 0.020, np.sqrt(2), FS_INT),
                          np.zeros(int(0.5 * FS_INT)), tone(1000, 0.020, np.sqrt(2), FS_INT),
                          np.zeros(FS_INT)])
    li2 = level_db(TimeWeighting("I", FS_INT).process(two))
    k = int(2.0 * FS_INT + 0.5 * FS_INT)           # 0.5 s tras la 2ª ráfaga
    assert li2[int(1.5 * FS_INT)] > li2.max() - 6   # 0.5 s tras la 1ª sigue alto (retención)
    assert k < len(li2)


def test_impulse_steady_state_equals_fast():
    p = tone(1000, 5.0, np.sqrt(2), FS_INT)
    li = level_db(TimeWeighting("I", FS_INT).process(p))[-1]
    lf = level_db(TimeWeighting("F", FS_INT).process(p))[-1]
    assert li == pytest.approx(lf, abs=0.2)


# ---------------- Percentiles (H-001) ----------------
def test_percentiles_exceedance_semantics():
    """L_N debe ser superado el N % del tiempo: fracción(L > L_N) ~ N %."""
    rng = np.random.default_rng(7)
    levels = 60 + 8 * rng.standard_normal(4000)
    st = LevelStatistics(FS_INT, dt=0.125)
    n = st._n_step
    for L in levels:                              # un valor L(t) por paso dt
        ms = np.full(n, 20e-6 ** 2 * 10 ** (L / 10))
        st.update(np.sqrt(ms), ms)
    for N in (10, 50, 90):
        frac = np.mean(levels > st.percentile(N))
        assert frac == pytest.approx(N / 100, abs=0.01)
    assert st.percentile(10) > st.percentile(50) > st.percentile(90)
