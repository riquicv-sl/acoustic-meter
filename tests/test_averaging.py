"""Tests del paso 2.2: promediado espectral y retención de picos."""
import numpy as np
import pytest
from scipy.special import polygamma

from acoustic_meter.core import PeakHold, SpectralAverager, SpectrumAnalyzer

FS = 48000


def db(x):
    return 10 * np.log10(x)


def sigma_db(k):
    """Desviación típica (dB) de una potencia promediada con K cuadros independientes."""
    return 10 / np.log(10) * np.sqrt(float(polygamma(1, k)))


# ---------------- lineal ----------------
def test_linear_equals_mean_of_last_m_frames():
    rng = np.random.default_rng(0)
    frames = [rng.random(64) for _ in range(40)]
    av = SpectralAverager("linear", m=8)
    for i, f in enumerate(frames):
        out = av.update(f)
        np.testing.assert_allclose(out, np.mean(frames[max(0, i - 7):i + 1], axis=0), atol=1e-12)


def test_linear_no_drift_over_many_updates():
    rng = np.random.default_rng(1)
    av = SpectralAverager("linear", m=16)
    last = []
    for _ in range(5000):
        f = rng.random(32) * 1e3
        last = (last + [f])[-16:]
        out = av.update(f)
    np.testing.assert_allclose(out, np.mean(last, axis=0), rtol=1e-12)


# ---------------- exponencial ----------------
def test_exponential_step_response_is_one_minus_exp_minus_one_at_tau():
    hop, tau = 0.01, 0.1
    av = SpectralAverager("exp", tau=tau, hop_s=hop)
    av.update(np.zeros(4))
    for _ in range(int(round(tau / hop))):
        out = av.update(np.ones(4))
    assert out[0] == pytest.approx(1 - np.exp(-1), abs=1e-9)


def test_exponential_first_frame_initializes_without_transient():
    av = SpectralAverager("exp", tau=1.0, hop_s=0.01)
    np.testing.assert_allclose(av.update(np.full(8, 5.0)), 5.0)


# ---------------- infinito ----------------
def test_infinite_is_exact_running_mean():
    rng = np.random.default_rng(2)
    data = rng.random((1000, 16))
    av = SpectralAverager("infinite")
    for row in data:
        out = av.update(row)
    np.testing.assert_allclose(out, data.mean(axis=0), atol=1e-12)
    assert av.count == 1000


def test_reset_clears_state():
    av = SpectralAverager("infinite")
    av.update(np.ones(4)); av.update(np.ones(4) * 3)
    av.reset()
    assert av.count == 0 and av.value is None
    np.testing.assert_allclose(av.update(np.full(4, 7.0)), 7.0)


# ---------------- estadística: la regla de promediar en potencia ----------------
def _noise_power_frames(n_frames, n_fft=1024, sigma=0.1, seed=3):
    """Cuadros de potencia de ruido blanco, sin solape (independientes), Hann."""
    an = SpectrumAnalyzer(FS, n_fft, "hann", overlap=0.0)
    x = np.random.default_rng(seed).standard_normal(n_fft * n_frames) * sigma
    return an, an.push_power(x)


def test_raw_periodogram_std_is_5p57_db():
    _, frames = _noise_power_frames(1)
    p = frames[0][10:-10]
    assert np.std(db(p)) == pytest.approx(sigma_db(1), rel=0.12)          # ~5.57 dB


def test_linear_averaging_reduces_variance_as_chi_square():
    m = 16
    _, frames = _noise_power_frames(m)
    av = SpectralAverager("linear", m=m)
    for f in frames:
        out = av.update(f)
    assert np.std(db(out[10:-10])) == pytest.approx(sigma_db(m), rel=0.15)  # ~1.10 dB


def test_exponential_variance_matches_effective_frames():
    tau, hop = 0.125, 1024 / FS
    an, frames = _noise_power_frames(400)
    av = SpectralAverager("exp", tau=tau, hop_s=hop)
    for f in frames:
        out = av.update(f)
    k = av.equivalent_frames
    assert np.std(db(out[10:-10])) == pytest.approx(sigma_db(k), rel=0.25)


def test_averaging_in_power_not_db_preserves_noise_level():
    """El promedio de potencia converge al valor teórico; el promedio de dB queda ~2.5 dB bajo."""
    an, frames = _noise_power_frames(300)
    teor = np.mean([f[10:-10].mean() for f in frames])
    av = SpectralAverager("infinite")
    for f in frames:
        out = av.update(f)
    assert db(out[10:-10].mean()) == pytest.approx(db(teor), abs=0.05)
    sesgo = db(teor) - np.mean([np.mean(db(f[10:-10])) for f in frames])
    assert 2.0 < sesgo < 3.0                                              # 2.51 dB (Euler-Mascheroni)


# ---------------- retención de picos ----------------
def test_peak_hold_forever_keeps_maximum():
    ph = PeakHold(None)
    ph.update(np.array([1.0, 5.0])); ph.update(np.array([3.0, 2.0]))
    np.testing.assert_allclose(ph.value, [3.0, 5.0])


@pytest.mark.parametrize("preset,rate", [("fast", 32.0), ("medium", 20.0), ("slow", 4.0)])
def test_peak_hold_decays_at_rate_db_per_second(preset, rate):
    hop = 0.01
    ph = PeakHold(preset, hop_s=hop)
    ph.update(np.array([1.0]))
    for _ in range(100):                                   # 1 s de silencio
        out = ph.update(np.array([0.0]))
    assert -db(out[0]) == pytest.approx(rate, abs=1e-6)


def test_peak_hold_follows_new_higher_peak_immediately():
    ph = PeakHold("fast", hop_s=0.01)
    ph.update(np.array([1.0])); ph.update(np.array([0.0]))
    out = ph.update(np.array([10.0]))
    assert out[0] == 10.0


def test_peak_hold_is_never_below_current_frame_and_above_average():
    an, frames = _noise_power_frames(60)
    hop = an.hop / FS
    av, ph = SpectralAverager("exp", tau=0.125, hop_s=hop), PeakHold("slow", hop_s=hop)
    for f in frames:
        a, p = av.update(f), ph.update(f)
        assert np.all(p >= f - 1e-18)
    assert np.mean(db(p[10:-10])) > np.mean(db(a[10:-10]))


# ---------------- integración con el analizador y validaciones ----------------
def test_for_analyzer_uses_real_hop():
    an = SpectrumAnalyzer(FS, 8192, "hann", overlap=0.75)
    av = SpectralAverager.for_analyzer(an, "exp", tau=0.125)
    assert av.hop_s == pytest.approx(an.hop / FS)
    assert PeakHold.for_analyzer(an, "fast").hop_s == pytest.approx(an.hop / FS)


def test_invalid_arguments():
    with pytest.raises(ValueError):
        SpectralAverager("db")
    with pytest.raises(ValueError):
        SpectralAverager("linear", m=0)
    with pytest.raises(ValueError):
        SpectralAverager("linear", m=1001)
    with pytest.raises(ValueError):
        SpectralAverager("exp", tau=0.1, hop_s=0.0)
    with pytest.raises(ValueError):
        PeakHold("turbo", hop_s=0.01)
    with pytest.raises(ValueError):
        PeakHold(10.0, hop_s=0.0)
    av = SpectralAverager("infinite"); av.update(np.ones(4))
    with pytest.raises(ValueError):
        av.update(np.ones(5))
