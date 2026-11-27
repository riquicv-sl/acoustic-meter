"""Tests del paso 2.1 (ventanas y analizador de espectro). Criterios: docs/FASE2_arquitectura.md §8."""
import numpy as np
import pytest

from acoustic_meter.core import SpectrumAnalyzer, get_window, weighting_response_db

FS, N = 48000, 8192
DF = FS / N
P0 = 20e-6


def tone_pa(freq, level_db_rms, n=N, fs=FS, phase=0.3):
    """Tono con nivel RMS dado en dB SPL, devuelto en Pa."""
    amp = P0 * 10 ** (level_db_rms / 20) * np.sqrt(2)
    return amp * np.sin(2 * np.pi * freq * np.arange(n) / fs + phase)


def peak_level_db(an, x, scale="rms"):
    p = an.power(x)
    return an.to_db(an.to_scale(p, scale), scale).max()


# ---------------- ventanas ----------------
@pytest.mark.parametrize("name,cg,enbw,scallop", [
    ("rectangular", 1.0, 1.0, 3.92),
    ("hann", 0.5, 1.5, 1.42),
    ("blackmanharris", 0.3588, 2.004, 0.83),
    ("flattop", 0.2156, 3.77, 0.01),
])
def test_window_constants_match_documented_table(name, cg, enbw, scallop):
    _, s = get_window(name, 4096)
    assert s.cg == pytest.approx(cg, abs=0.001)
    assert s.enbw_bins == pytest.approx(enbw, abs=0.01)
    assert s.scallop_db == pytest.approx(scallop, abs=0.02)


def test_window_aliases_and_errors():
    assert get_window("Hanning", 1024)[1].name == "hann"
    assert get_window("Uniform", 1024)[1].name == "rectangular"
    assert get_window("Flat Top", 1024)[1].name == "flattop"
    with pytest.raises(ValueError):
        get_window("no_existe", 1024)


def test_window_is_read_only():
    w, _ = get_window("hann", 1024)
    with pytest.raises(ValueError):
        w[0] = 5.0


# ---------------- prueba #1: amplitud con Flat-top ----------------
@pytest.mark.parametrize("f", [1000.0, 1234.567, 3000.3, 5000.9, 997.2, 10000.77])
def test_flattop_tone_amplitude_within_0p1_db(f):
    an = SpectrumAnalyzer(FS, N, "flattop", scale="rms")
    assert peak_level_db(an, tone_pa(f, 94.0)) == pytest.approx(94.0, abs=0.1)


# ---------------- prueba #2: escalopeo con Hann ----------------
def test_hann_scalloping_at_half_bin():
    an = SpectrumAnalyzer(FS, N, "hann", scale="rms")
    k = 400
    centro = peak_level_db(an, tone_pa(k * DF, 94.0))
    medio = peak_level_db(an, tone_pa((k + 0.5) * DF, 94.0))
    assert centro == pytest.approx(94.0, abs=0.05)
    assert centro - medio == pytest.approx(1.42, abs=0.05)
    assert centro - medio <= 1.45


# ---------------- prueba #3: PSD de ruido blanco ----------------
def test_white_noise_psd_matches_theory():
    sigma = 0.1                                      # Pa
    x = np.random.default_rng(1).standard_normal(N * 300) * sigma
    an = SpectrumAnalyzer(FS, N, "hann", overlap=0.5, scale="psd")
    frames = an.push(x)
    psd = np.mean(frames, axis=0)[50:-50]
    esperado = sigma ** 2 / (FS / 2)
    assert 10 * np.log10(psd.mean() / esperado) == pytest.approx(0.0, abs=0.1)


# ---------------- prueba #4: Parseval ----------------
@pytest.mark.parametrize("win", ["rectangular", "hann", "blackmanharris", "flattop"])
def test_parseval_exact_identity_with_weighted_mean_square(win):
    """sum(S_k) df == sum((w x)^2) / sum(w^2)  (identidad exacta)."""
    rng = np.random.default_rng(2)
    x = tone_pa(1000, 80.0) + 0.05 * rng.standard_normal(N)
    an = SpectrumAnalyzer(FS, N, win, scale="psd")
    w, s = get_window(win, N)
    psd = an.to_scale(an.power(x), "psd")
    lhs = psd.sum() * an.df
    rhs = np.sum((w * x) ** 2) / s.sum_w2
    assert lhs == pytest.approx(rhs, rel=1e-9)


def test_total_power_uses_enbw_not_raw_sum():
    x = tone_pa(2000, 90.0) + 0.02 * np.random.default_rng(3).standard_normal(N)
    an = SpectrumAnalyzer(FS, N, "hann")
    p = an.power(x)
    ms = np.mean(x ** 2)
    assert an.total_power(p) == pytest.approx(ms, rel=0.03)
    assert 10 * np.log10(np.sum(p) / ms) > 1.5       # sumar sin ENBW sobreestima (~1.76 dB)


# ---------------- coherencia entre escalas ----------------
def test_scales_are_consistent():
    an = SpectrumAnalyzer(FS, N, "hann")
    p = an.power(tone_pa(1500, 85.0) + 0.01 * np.random.default_rng(4).standard_normal(N))
    inner = slice(1, -1)
    assert np.allclose(an.to_scale(p, "rms") ** 2, p)
    assert np.allclose((an.to_scale(p, "psd") * an.enbw_hz)[inner], p[inner])
    assert np.allclose(an.to_scale(p, "amplitude")[inner], an.to_scale(p, "rms")[inner] * np.sqrt(2))
    assert np.allclose(an.to_scale(p, "asd") ** 2, an.to_scale(p, "psd"))


# ---------------- ponderación y compensación ----------------
def test_spectral_weighting_total_level_matches_analytic_response():
    """El nivel ponderado de un tono se lee con la potencia TOTAL (suma de líneas / ENBW)."""
    for kind in ("A", "C"):
        an = SpectrumAnalyzer(FS, N, "flattop", scale="rms", weighting=kind)
        for f in (100.0, 250.0, 1000.0, 4000.0, 12500.0):
            esperado = 94.0 + weighting_response_db(f, kind)[0]
            nivel = an.total_level_db(an.power(tone_pa(f, 94.0)))
            assert nivel == pytest.approx(esperado, abs=0.1), (kind, f)


def test_weighted_peak_bin_reading_is_unreliable_where_weighting_is_steep():
    """Documenta una limitación real: a 100 Hz la ponderación A sube ~0.8 dB por línea
    (N=8192, fs=48k), así que el MÁXIMO de la FFT se desplaza a una línea vecina y
    sobreestima ~0.5 dB. Para el nivel ponderado se debe usar total_level_db."""
    an = SpectrumAnalyzer(FS, N, "flattop", scale="rms", weighting="A")
    x = tone_pa(100.0, 94.0)
    esperado = 94.0 + weighting_response_db(100.0, "A")[0]
    p = an.power(x)
    pico = peak_level_db(an, x)
    assert pico - esperado > 0.3                       # el máximo está sesgado
    assert abs(an.total_level_db(p) - esperado) < 0.1  # la potencia total no


def test_weighting_removes_dc_for_a_and_c():
    x = tone_pa(1000, 70.0) + 0.5                    # continua de 0.5 Pa
    for kind in ("A", "C"):
        an = SpectrumAnalyzer(FS, N, "hann", weighting=kind)
        assert an.power(x)[0] == 0.0
    assert SpectrumAnalyzer(FS, N, "hann", weighting="Z").power(x)[0] > 0.1


class _Mic:
    def offset_db(self, f):
        return np.full(len(f), 3.0)


def test_mic_compensation_is_subtracted():
    x = tone_pa(1000, 94.0)
    sin = peak_level_db(SpectrumAnalyzer(FS, N, "flattop"), x)
    con = peak_level_db(SpectrumAnalyzer(FS, N, "flattop", mic_comp=_Mic()), x)
    assert sin - con == pytest.approx(3.0, abs=1e-9)


# ---------------- prueba #7: streaming ----------------
def test_streaming_equals_single_push_for_any_block_size():
    x = np.random.default_rng(5).standard_normal(N * 7 + 123) * 0.05
    ref = SpectrumAnalyzer(FS, 2048, "hann", overlap=0.75).push(x)
    an = SpectrumAnalyzer(FS, 2048, "hann", overlap=0.75)
    rng = np.random.default_rng(6)
    got, i = [], 0
    while i < len(x):
        n = int(rng.integers(1, 3000))
        got += an.push(x[i:i + n])
        i += n
    assert len(got) == len(ref)
    for a, b in zip(got, ref):
        np.testing.assert_allclose(a, b, atol=1e-12)


@pytest.mark.parametrize("overlap", [0.0, 0.5, 0.75])
def test_frame_count_and_hop(overlap):
    n_fft, total = 1024, 10000
    an = SpectrumAnalyzer(FS, n_fft, "hann", overlap=overlap)
    frames = an.push(np.zeros(total))
    hop = round(n_fft * (1 - overlap))
    assert an.hop == hop
    assert len(frames) == (total - n_fft) // hop + 1
    assert frames[0].shape == (n_fft // 2 + 1,)


def test_invalid_arguments():
    with pytest.raises(ValueError):
        SpectrumAnalyzer(FS, 1000 + 1)
    with pytest.raises(ValueError):
        SpectrumAnalyzer(FS, 1024, overlap=1.0)
    with pytest.raises(ValueError):
        SpectrumAnalyzer(FS, 1024, scale="db")
