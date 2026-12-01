"""Paso 2.4: validación cruzada entre tres caminos de cálculo independientes.

  A. Espectro FFT (SpectrumAnalyzer, ponderación analítica en frecuencia)
  B. Sonómetro (SoundLevelMeter: remuestreo x2 + filtros IIR + detector)
  C. Banco de octavas IEC 61260 (OctaveFilterBank) frente a bandas integradas desde la FFT

Además se compara cada camino con una PREDICCIÓN hecha con su propia respuesta en frecuencia
sobre la misma realización de ruido: si coinciden, la cadena en streaming no introduce error
y toda diferencia entre caminos se explica por la respuesta de los filtros.
"""
import numpy as np
import pytest

from acoustic_meter.core import (
    Calibration, FrequencyWeighting, OctaveFilterBank, SoundLevelMeter, SpectralAverager,
    SpectrumAnalyzer, StreamingUpsampler, fractional_octave_from_fft, weighting_response_db,
)

FS, FS_INT, SECS, RMS_PA = 48000, 96000, 60, 0.2
P0 = 20e-6
GRID = np.linspace(0.0, FS / 2, 240001)               # rejilla de respuestas (0.1 Hz)

_cache: dict = {}


def cached(key, fn):
    if key not in _cache:
        _cache[key] = fn()
    return _cache[key]


def make_noise(kind, seed=11):
    n = FS * SECS
    X = np.fft.rfft(np.random.default_rng(seed).standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / FS)
    if kind == "pink":
        X[1:] /= np.sqrt(f[1:])
        X[0] = 0
    x = np.fft.irfft(X, n)
    return x / np.sqrt(np.mean(x ** 2)) * RMS_PA            # Pa; 80 dB SPL


def noise(kind):
    return cached(("noise", kind), lambda: make_noise(kind))


def level(ms):
    return 10 * np.log10(ms / P0 ** 2)


# ------------------------------------------------------------------ cálculo de referencia
def spectral_terms(x):
    Xk = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / FS)
    w = np.full(len(Xk), 2.0)
    w[0] = w[-1] = 1.0
    return np.abs(Xk) ** 2 * w / len(x) ** 2, f           # potencia por línea (Parseval), f


def interp_gain_db(f, gain_db_on_grid):
    return np.interp(f, GRID, gain_db_on_grid)


def ideal_level(kind, wk):
    p, f = spectral_terms(noise(kind))
    g = np.ones(len(f)) if wk == "Z" else 10 ** (weighting_response_db(np.maximum(f, 1e-3), wk) / 10)
    if wk != "Z":
        g[0] = 0.0
    return float(level(np.sum(p * g)))


def predicted_slm_level(kind, wk):
    """Nivel que debe dar el sonómetro según la respuesta real de sus filtros."""
    p, f = spectral_terms(noise(kind))
    up = StreamingUpsampler(2).response_db(GRID, FS_INT)
    wt = (np.zeros_like(GRID) if wk == "Z"
          else FrequencyWeighting(wk, FS_INT).response_db(np.maximum(GRID, 1e-3)))
    g = 10 ** (interp_gain_db(f, up + wt) / 10)
    if wk != "Z":
        g[0] = 0.0
    return float(level(np.sum(p * g)))


def fft_total_level(kind, wk):
    def run():
        an = SpectrumAnalyzer(FS, 16384, "hann", overlap=0.5, weighting=wk)
        av = SpectralAverager("infinite")
        for pw in an.push_power(noise(kind)):
            out = av.update(pw)
        return an.total_level_db(out)
    return cached(("fft", kind, wk), run)


def slm_leq(kind, wk):
    def run():
        m = SoundLevelMeter(FS, wk, "F", Calibration(1.0))
        x = noise(kind)
        for i in range(0, len(x), 4800):
            out = m.process(x[i:i + 4800])
        return out["stats"]["Leq"]
    return cached(("slm", kind, wk), run)


CASES = [(k, w) for k in ("pink", "white") for w in ("Z", "C", "A")]


# ------------------------------------------------------------------ nivel total
def test_noise_generator_level():
    for kind in ("pink", "white"):
        assert level(np.mean(noise(kind) ** 2)) == pytest.approx(80.0, abs=1e-9)


@pytest.mark.parametrize("kind,wk", CASES)
def test_fft_total_level_matches_analytic_ideal(kind, wk):
    """El camino FFT reproduce el cálculo analítico dentro de 0.05 dB (medido: <= 0.016 dB)."""
    assert fft_total_level(kind, wk) == pytest.approx(ideal_level(kind, wk), abs=0.05)


@pytest.mark.parametrize("kind,wk", CASES)
def test_slm_equals_prediction_from_its_own_filter_response(kind, wk):
    """La cadena en streaming (remuestreo + IIR + detector) no añade error: medido = previsto."""
    assert slm_leq(kind, wk) == pytest.approx(predicted_slm_level(kind, wk), abs=0.01)


@pytest.mark.parametrize("wk", ["Z", "C", "A"])
def test_pink_noise_fft_vs_slm_within_0p15_db(wk):
    """Criterio #5 del documento (<= 0.5 dB), cumplido con margen: medido <= 0.07 dB."""
    assert abs(fft_total_level("pink", wk) - slm_leq("pink", wk)) <= 0.15


@pytest.mark.parametrize("wk", ["Z", "C", "A"])
def test_white_noise_gap_is_explained_by_filter_response(wk):
    """Con ruido blanco hasta Nyquist el sonómetro lee menos que la FFT por el corte del
    remuestreador (0,95 Nyquist): en Z unos -0,2 dB. Con ponderación A o C esa banda (22,8-24 kHz)
    pesa muy poco y, desde la corrección del diseño digital (auditoría #005), la diferencia cae
    de -0,26 dB a -0,04 dB. En todos los casos coincide con la prevista por las respuestas de los
    filtros (±0,03 dB), de modo que no queda error sin explicar."""
    medida = slm_leq("white", wk) - fft_total_level("white", wk)
    prevista = predicted_slm_level("white", wk) - ideal_level("white", wk)
    if wk == "Z":
        assert -0.40 < medida < -0.15
    else:
        assert abs(medida) < 0.10
    assert medida == pytest.approx(prevista, abs=0.03)


# ------------------------------------------------------------------ bandas de octava
def band_run(frac):
    def run():
        m = SoundLevelMeter(FS, "Z", "F", Calibration(1.0), octave_fraction=frac)
        x = noise("pink")
        for i in range(0, len(x), 4800):
            m.process(x[i:i + 4800])
        an = SpectrumAnalyzer(FS, 65536, "hann", overlap=0.5, weighting="Z")
        av = SpectralAverager("infinite")
        for pw in an.push_power(x):
            out = av.update(pw)
        nom_f, _, lev_f = fractional_octave_from_fft(out, an, frac, 20, 20000)
        return m.octave, dict(zip(nom_f, lev_f))
    return cached(("bands", frac), run)


def nbw_excess_db(bank, i, resp_db):
    """Exceso (dB) del ancho de banda de ruido del filtro i frente a la banda ideal [f1, f2]."""
    p = 10 ** (resp_db[i] / 10)
    sel = (GRID >= bank.f1[i] / 2) & (GRID <= min(bank.f2[i] * 2, FS / 2))
    return 10 * np.log10(np.trapezoid(p[sel], GRID[sel]) / (bank.f2[i] - bank.f1[i]))


@pytest.mark.parametrize("frac", [1, 3])
def test_butterworth_noise_bandwidth_excess_matches_theory(frac):
    """Un Butterworth de orden 3 con -3 dB en los bordes tiene un ancho de banda de ruido
    (pi/6)/sin(pi/6) = 1.047 veces el ideal: +0.20 dB. Se mide sobre la respuesta real."""
    bank = OctaveFilterBank(FS_INT, frac)
    resp = cached(("resp", frac), lambda: bank.response_db(GRID))
    teorico = 10 * np.log10((np.pi / 6) / np.sin(np.pi / 6))
    for i, nom in enumerate(bank.nominal):
        if bank.f2[i] < 0.8 * FS / 2:                     # fuera de la zona del corte del remuestreador
            assert nbw_excess_db(bank, i, resp) == pytest.approx(teorico, abs=0.03), nom


@pytest.mark.parametrize("frac,lo,hi", [(1, 31.5, 8000), (3, 20, 16000)])
def test_octave_bank_vs_fft_bands_differ_by_noise_bandwidth_excess(frac, lo, hi):
    """Banco IEC 61260 menos bandas integradas de la FFT (banda ideal) = exceso de ancho de
    banda de ruido del filtro (~ +0.19 dB), en todas las bandas, para ruido rosa."""
    bank, fft_bands = band_run(frac)
    resp = cached(("resp", frac), lambda: OctaveFilterBank(FS_INT, frac).response_db(GRID))
    lev_bank = bank.leq_db()
    probadas = 0
    for i, nom in enumerate(bank.nominal):
        if not lo <= nom <= hi or not np.isfinite(fft_bands.get(nom, np.nan)):
            continue
        dif = lev_bank[i] - fft_bands[nom]
        esperado = nbw_excess_db(bank, i, resp)
        # tolerancia 0.12 dB: error estadístico entre dos estimadores de la misma realización
        assert dif == pytest.approx(esperado, abs=0.12), (frac, nom, dif, esperado)
        probadas += 1
    assert probadas >= (9 if frac == 1 else 29)


def test_octave_bank_streaming_equals_prediction_from_response():
    """Banco 1/1 medido = previsto con su respuesta real (incluye decimación y fase de bloques)."""
    bank, _ = band_run(1)
    resp = cached(("resp", 1), lambda: bank.response_db(GRID))        # incluye cadena anti-alias
    p, f = spectral_terms(noise("pink"))
    up = StreamingUpsampler(2).response_db(GRID, FS_INT)
    for i, nom in enumerate(bank.nominal):
        g = 10 ** (interp_gain_db(f, resp[i] + up) / 10)
        previsto = level(np.sum(p * g))
        assert bank.leq_db()[i] == pytest.approx(previsto, abs=0.03), nom


def test_band_power_sum_matches_in_band_power():
    """La suma de las bandas 1/3 de la FFT reproduce la potencia de la misma realización
    contenida entre el borde inferior de 20 Hz y el superior de 20 kHz. (El ruido rosa generado
    tiene energia desde ~0.02 Hz: la mitad queda fuera de 20 Hz-20 kHz, -3.1 dB respecto al total.)
    El banco IEC queda +0.19 dB por encima (exceso de ancho de banda de ruido)."""
    from acoustic_meter.core import band_center_frequencies, band_edges
    bank, fft_bands = band_run(3)
    exact, _ = band_center_frequencies(3, 20.0, 20000.0)
    lo, hi = band_edges(exact, 3)
    p, f = spectral_terms(noise("pink"))
    en_banda = level(np.sum(p[(f >= lo[0]) & (f < hi[-1])]))
    suma_fft = 10 * np.log10(np.sum(10 ** (np.array([v for v in fft_bands.values()
                                                     if np.isfinite(v)]) / 10)))
    assert suma_fft == pytest.approx(en_banda, abs=0.1)
    suma_banco = 10 * np.log10(np.sum(10 ** (bank.leq_db() / 10)))
    assert suma_banco - suma_fft == pytest.approx(0.19, abs=0.06)
