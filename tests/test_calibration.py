"""Tests del paso 2.3: calibración con calibrador y compensación de micrófono."""
import numpy as np
import pytest

from acoustic_meter.core import (
    MicCompensation, SpectrumAnalyzer, measure_calibrator, overload_detected,
    save_calibration, load_calibration, SoundLevelMeter,
)

FS = 48000
P0 = 20e-6


def tone_fs(freq, rms_dbfs, secs=5.0, fs=FS, noise_dbfs=None, seed=0):
    n = int(secs * fs)
    t = np.arange(n) / fs
    x = np.sqrt(2) * 10 ** (rms_dbfs / 20) * np.sin(2 * np.pi * freq * t + 0.4)
    if noise_dbfs is not None:
        x = x + 10 ** (noise_dbfs / 20) * np.random.default_rng(seed).standard_normal(n)
    return x


def spl_of(result, x):
    """Nivel SPL (dB) del RMS de x con la calibración obtenida."""
    return 20 * np.log10(np.sqrt(np.mean(x ** 2)) * result.pa_per_fs / P0)


# ---------------- prueba #6: calibración con tono de 94 dB ----------------
def test_calibration_94db_error_below_0p1_db():
    x = tone_fs(1000, -20.0, noise_dbfs=-70.0)
    r = measure_calibrator(x, FS, 94.0, 1000.0)
    assert r.accepted, r.reason
    assert spl_of(r, x) == pytest.approx(94.0, abs=0.1)
    assert r.stability_db < 0.01
    assert r.snr_db > 40


def test_calibration_pistonphone_250hz_114db():
    x = tone_fs(250, -15.0, noise_dbfs=-65.0)
    r = measure_calibrator(x, FS, 114.0, 250.0)
    assert r.accepted, r.reason
    assert spl_of(r, x) == pytest.approx(114.0, abs=0.1)


def test_narrowband_rms_rejects_out_of_band_hum():
    """Un zumbido de 50 Hz a -26 dBFS infla ~1 dB el RMS de banda ancha; el de banda estrecha no."""
    hum = tone_fs(50, -26.0)
    x = tone_fs(1000, -20.0) + hum
    r = measure_calibrator(x, FS, 94.0, 1000.0, min_snr_db=3.0)
    assert r.accepted, r.reason
    assert 20 * np.log10(r.rms_fs) == pytest.approx(-20.0, abs=0.02)
    broadband_db = 20 * np.log10(np.sqrt(np.mean(x ** 2)))
    assert broadband_db - (-20.0) > 0.9                          # lo que habría medido un RMS simple


def test_pressure_correction_shifts_factor():
    x = tone_fs(1000, -20.0)
    a = measure_calibrator(x, FS, 94.0, 1000.0)
    b = measure_calibrator(x, FS, 94.0, 1000.0, pressure_correction_db=-0.5)
    assert 20 * np.log10(b.pa_per_fs / a.pa_per_fs) == pytest.approx(-0.5, abs=1e-9)


def test_spl_offset_is_consistent_with_dbfs():
    x = tone_fs(1000, -23.0)
    r = measure_calibrator(x, FS, 94.0, 1000.0)
    assert -23.0 + r.spl_offset_db == pytest.approx(94.0, abs=0.05)


# ---------------- rechazos ----------------
def test_rejects_unstable_level():
    x = np.concatenate([tone_fs(1000, -20.0, secs=1), tone_fs(1000, -19.0, secs=1),
                        tone_fs(1000, -20.0, secs=1), tone_fs(1000, -19.0, secs=1)])
    r = measure_calibrator(x, FS, 94.0, 1000.0)
    assert not r.accepted and "estabilidad" in r.reason
    assert r.stability_db > 0.3
    with pytest.raises(ValueError):
        r.to_calibration()


def test_rejects_wrong_frequency():
    r = measure_calibrator(tone_fs(800, -20.0), FS, 94.0, 1000.0)
    assert not r.accepted and "no se detecta" in r.reason


def test_rejects_overload_and_low_level_and_noisy():
    assert "sobrecarga" in measure_calibrator(np.clip(tone_fs(1000, -1.0) * 1.5, -1, 1),
                                              FS, 94.0, 1000.0).reason
    assert "baja" in measure_calibrator(tone_fs(1000, -75.0), FS, 94.0, 1000.0).reason
    r = measure_calibrator(tone_fs(1000, -30.0, noise_dbfs=-24.0), FS, 94.0, 1000.0)
    assert not r.accepted and "señal/ruido" in r.reason


def test_rejects_too_short_recording():
    with pytest.raises(ValueError):
        measure_calibrator(tone_fs(1000, -20.0, secs=1.5), FS, 94.0, 1000.0)


def test_overload_counter():
    x = np.array([0.1, 0.995, -1.0, 0.5, -0.99])
    assert overload_detected(x) == 3
    assert overload_detected(x * 0.1) == 0


# ---------------- sesión ----------------
def test_save_load_round_trip(tmp_path):
    r = measure_calibrator(tone_fs(1000, -20.0), FS, 94.0, 1000.0)
    p = tmp_path / "cal.json"
    save_calibration(p, r, device="Interfaz USB", timestamp="2026-11-26T19:00:00+00:00")
    r2 = load_calibration(p)
    assert r2.pa_per_fs == r.pa_per_fs and r2.spl_offset_db == r.spl_offset_db
    assert r2.to_calibration().pa_per_fs == r.pa_per_fs
    assert '"device": "Interfaz USB"' in p.read_text(encoding="utf-8")


def test_load_invalid_and_save_rejected(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("no es json", encoding="utf-8")
    with pytest.raises(ValueError):
        load_calibration(bad)
    bad.write_text('{"format": 99}', encoding="utf-8")
    with pytest.raises(ValueError):
        load_calibration(bad)
    rechazada = measure_calibrator(tone_fs(800, -20.0), FS, 94.0, 1000.0)
    with pytest.raises(ValueError):
        save_calibration(tmp_path / "x.json", rechazada)


def test_calibration_feeds_sound_level_meter():
    """Extremo a extremo: calibrar con 94 dB y medir otro tono 20 dB más bajo en Z."""
    r = measure_calibrator(tone_fs(1000, -20.0), FS, 94.0, 1000.0)
    m = SoundLevelMeter(FS, "Z", "F", r.to_calibration())
    out = m.process(tone_fs(1000, -40.0, secs=4.0))
    assert out["stats"]["Leq"] == pytest.approx(74.0, abs=0.15)


# =====================================================================================
#  MicCompensation
# =====================================================================================
MIC_TXT = (
    "; Micrófono de prueba\n"
    "100\t-10.0\n"
    "500\t-5.0\n"
    "1000\t0.0\n"
    "2000\t2.0\n"
    "10000\t-5.0\n"
    "15000\t-15.0\n"
)


def test_mic_file_parsing_exact_points_and_edges(tmp_path):
    p = tmp_path / "mic.mic"
    p.write_text(MIC_TXT, encoding="utf-8")
    mc = MicCompensation.from_file(p)
    assert mc.legend == "Micrófono de prueba" and mc.smooth
    np.testing.assert_allclose(mc.offset_db(mc.freqs), mc.offsets, atol=1e-9)   # pasa por los puntos
    np.testing.assert_allclose(mc.offset_db([20, 50]), [-10.0, -10.0])           # mantiene el extremo
    np.testing.assert_allclose(mc.offset_db([20000]), [-15.0])
    assert mc.offset_db([0.0])[0] == -10.0                                       # continua


def test_pchip_does_not_overshoot_on_steps():
    mc = MicCompensation([100, 200, 400, 800, 1600], [0, 0, 10, 10, 10])
    f = np.geomspace(100, 1600, 500)
    o = mc.offset_db(f)
    assert o.min() >= -1e-9 and o.max() <= 10 + 1e-9
    assert np.all(np.diff(o) >= -1e-9)                                           # monótona


def test_spline_off_uses_linear_in_log_f(tmp_path):
    p = tmp_path / "m.mic"
    p.write_text("; leyenda\n;SPLINE OFF\n100 0\n1000 10\n10000 30\n", encoding="utf-8")
    mc = MicCompensation.from_file(p)
    assert not mc.smooth
    assert mc.offset_db([np.sqrt(100 * 1000)])[0] == pytest.approx(5.0, abs=1e-9)


def test_decimal_comma_and_spaces(tmp_path):
    p = tmp_path / "m.mic"
    p.write_text("100,5  -1,5\n1000  0\n10000\t2,25\n", encoding="utf-8")
    mc = MicCompensation.from_file(p)
    np.testing.assert_allclose(mc.freqs, [100.5, 1000, 10000])
    np.testing.assert_allclose(mc.offsets, [-1.5, 0, 2.25])


def test_round_trip_write_read(tmp_path):
    a = MicCompensation([63, 250, 1000, 8000], [-3.2, 0.5, 0.0, 4.1], legend="Prueba ñ")
    p = tmp_path / "out.mic"
    a.write(p)
    b = MicCompensation.from_file(p)
    np.testing.assert_allclose(b.freqs, a.freqs)
    np.testing.assert_allclose(b.offsets, a.offsets, atol=1e-4)
    assert b.legend == "Prueba ñ"


@pytest.mark.parametrize("f,o", [
    ([100, 200], [0, 1]),                      # menos de 3 puntos
    ([100, 100, 300], [0, 1, 2]),              # frecuencia repetida
    ([300, 200, 100], [0, 1, 2]),              # decreciente
    ([0, 100, 200], [0, 1, 2]),                # frecuencia 0
    ([100, 200, 300], [0, np.nan, 2]),         # no finito
])
def test_invalid_mic_tables(f, o):
    with pytest.raises(ValueError):
        MicCompensation(f, o)


def test_invalid_mic_file_lines(tmp_path):
    p = tmp_path / "m.mic"
    p.write_text("100 0\nmil 3\n200 1\n300 2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="línea 2"):
        MicCompensation.from_file(p)
    p.write_text("100,0\n200,1\n300,2\n", encoding="utf-8")                  # coma como separador
    with pytest.raises(ValueError, match="dos columnas"):
        MicCompensation.from_file(p)


def test_mic_compensation_applied_in_spectrum_analyzer():
    """Un tono de 2 kHz con offset de +2 dB en la tabla se muestra 2 dB más bajo (se resta)."""
    mc = MicCompensation([100, 1000, 2000, 10000], [0.0, 0.0, 2.0, 2.0])
    n, f0 = 8192, 2000.0
    x = P0 * 10 ** (94 / 20) * np.sqrt(2) * np.sin(2 * np.pi * f0 * np.arange(n) / FS)
    a0 = SpectrumAnalyzer(FS, n, "flattop")
    a1 = SpectrumAnalyzer(FS, n, "flattop", mic_comp=mc)
    assert a0.total_level_db(a0.power(x)) - a1.total_level_db(a1.power(x)) == pytest.approx(2.0, abs=0.02)
