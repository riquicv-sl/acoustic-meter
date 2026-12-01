"""Paso 2.5 (parte sin Qt): cadena de análisis para las vistas y lógica de visualización."""
import time

import numpy as np
import pytest

from acoustic_meter.controllers.spectrum_pipeline import (
    AVERAGING_PRESETS, AnalysisSettings, SpectrumPipeline)
from acoustic_meter.core import Calibration
from acoustic_meter.ui.display_logic import (
    DB_FLOOR, LogResampler, SpectrogramBuffer, nearest_line, peak_frequency)

FS = 48000


def tone(f, pa_rms, secs, fs=FS):
    t = np.arange(int(secs * fs)) / fs
    return np.sqrt(2) * pa_rms * np.sin(2 * np.pi * f * t)


def run(pipe, x, block=2400):
    frames = []
    for i in range(0, len(x), block):
        frames += pipe.push(x[i:i + block])
    return frames


# ------------------------------------------------------------------ pipeline
def test_pipeline_tone_level_and_total():
    """Tono de 94 dB SPL (1 Pa rms) con FS=1 Pa: nivel total 94 dB y pico de 94 dB (flat-top)."""
    pipe = SpectrumPipeline(FS, Calibration(1.0), AnalysisSettings(window="flattop"))
    frames = run(pipe, tone(1000.0, 1.0, 3.0) * 0.5)      # 0.5 FS pico -> pa_per_fs 2
    pipe2 = SpectrumPipeline(FS, Calibration(2.0), AnalysisSettings(window="flattop"))
    frames = run(pipe2, tone(1000.0, 1.0, 3.0) / 2.0)     # señal en FS: 1 Pa rms / 2
    f = frames[-1]
    assert f.total_db == pytest.approx(94.0, abs=0.05)
    assert f.avg_db.max() == pytest.approx(94.0, abs=0.1)
    assert not f.overload and f.peak_db is None


def test_pipeline_frame_timing_and_count():
    pipe = SpectrumPipeline(FS, settings=AnalysisSettings(n_fft=8192, overlap=0.5))
    frames = run(pipe, np.zeros(FS * 2))
    assert len(frames) == (FS * 2 - 8192) // 4096 + 1
    assert frames[0].time_s == pytest.approx(8192 / FS)
    assert frames[1].time_s - frames[0].time_s == pytest.approx(4096 / FS)


def test_pipeline_overload_flag_only_on_next_frame_and_clears():
    pipe = SpectrumPipeline(FS)
    x = np.zeros(FS)
    x[100] = 1.0                                           # recorte
    frames = run(pipe, x)
    assert frames[0].overload and not any(f.overload for f in frames[1:])


def test_pipeline_peak_hold_above_average_and_decays():
    pipe = SpectrumPipeline(FS, settings=AnalysisSettings(peak_hold="fast", averaging="Lento (1 s)"))
    x = np.concatenate([tone(1000.0, 0.1, 1.0), np.zeros(FS * 2)])
    frames = run(pipe, x)
    k = np.argmax(frames[5].avg_db)
    assert all(f.peak_db[k] >= f.avg_db[k] - 1e-9 for f in frames)
    assert frames[-1].peak_db[k] < frames[len(frames) // 3].peak_db[k]       # cae con el tiempo


def test_pipeline_configure_resets_and_changes_resolution():
    pipe = SpectrumPipeline(FS)
    run(pipe, tone(1000.0, 1.0, 1.0))
    pipe.configure(n_fft=16384, weighting="A")
    assert len(pipe.analyzer.freqs) == 16384 // 2 + 1
    assert pipe.settings.weighting == "A"
    assert run(pipe, np.zeros(1000)) == []                  # sin cuadro completo aún


def test_all_averaging_presets_build():
    for name in AVERAGING_PRESETS:
        SpectrumPipeline(FS, settings=AnalysisSettings(averaging=name))


def test_pipeline_cpu_budget():
    """Criterio #8 (solo el cálculo, sin dibujar): FFT 8192, 50 % de solape, promedio, picos."""
    pipe = SpectrumPipeline(FS, settings=AnalysisSettings(peak_hold="medium"))
    x = np.random.default_rng(1).standard_normal(FS * 10) * 0.1
    t0 = time.process_time()
    frames = run(pipe, x)
    cpu = (time.process_time() - t0) / 10.0                 # s de CPU por s de señal
    print(f"\nCPU pipeline: {cpu * 100:.2f} % de un núcleo ({len(frames) / 10:.1f} cuadros/s)")
    assert cpu < 0.05                                       # mitad del presupuesto del 10 %


# ------------------------------------------------------------------ LogResampler
def test_log_resampler_centers_and_tone_survives_max_binning():
    freqs = np.fft.rfftfreq(8192, 1 / FS)
    rs = LogResampler(freqs, 20, 20000, 512)
    assert rs.centers[0] > 20 and rs.centers[-1] < 20000
    assert np.all(np.diff(np.log10(rs.centers)) == pytest.approx(np.diff(np.log10(rs.centers))[0]))
    y = np.full(len(freqs), 0.0)
    k = np.argmin(abs(freqs - 15000))
    y[k] = 80.0                                             # línea aislada en agudos
    out = rs(y)
    assert out.max() == 80.0                                # el máximo no se pierde
    assert out[np.argmin(abs(rs.centers - freqs[k]))] == 80.0


def test_log_resampler_low_columns_interpolate_linear_ramp():
    freqs = np.fft.rfftfreq(8192, 1 / FS)
    rs = LogResampler(freqs, 20, 20000, 512)
    y = 0.1 * freqs                                         # rampa lineal en Hz
    out = rs(y)
    empty = ~rs._populated                                  # columnas sin ninguna línea de FFT
    assert empty.sum() > 100                                # hasta ~430 Hz con N = 8192
    assert out[empty] == pytest.approx(0.1 * rs.centers[empty], rel=1e-9)   # interpolación exacta
    full = rs._populated                                    # con líneas: máximo de la rampa en la columna
    assert np.all(out[full] <= 0.1 * rs.edges[1:][full] + 1e-9)
    assert np.all(out[full] >= 0.1 * rs.edges[:-1][full] - 1e-9)


def test_log_resampler_invalid_range():
    with pytest.raises(ValueError):
        LogResampler(np.arange(10.0), 100, 50)


# ------------------------------------------------------------------ SpectrogramBuffer
def test_spectrogram_buffer_order_wrap_and_fill():
    b = SpectrogramBuffer(4, 3)
    assert np.all(b.image() == DB_FLOOR)
    for v in range(6):                                      # da la vuelta al búfer
        b.push(np.full(3, float(v)))
    newest_first = b.image()
    assert newest_first[:, 0].tolist() == [5.0, 4.0, 3.0, 2.0]
    assert b.image(newest_first=False)[:, 0].tolist() == [2.0, 3.0, 4.0, 5.0]
    assert b.count == 6
    b.clear()
    assert np.all(b.image() == DB_FLOOR)
    with pytest.raises(ValueError):
        b.push(np.zeros(4))


# ------------------------------------------------------------------ peak_frequency / cursor
@pytest.mark.parametrize("f0", [1000.0, 1003.7, 1007.3, 2500.4, 123.4])
def test_peak_frequency_hann_within_fraction_of_bin(f0):
    pipe = SpectrumPipeline(FS, Calibration(1.0), AnalysisSettings(averaging="Infinito"))
    fr = run(pipe, tone(f0, 0.5, 2.0))[-1]
    f, lev = peak_frequency(fr.freqs, fr.avg_db)
    df = fr.freqs[1]
    assert abs(f - f0) < 0.15 * df                          # parábola sobre log-magnitud con Hann
    assert lev == pytest.approx(20 * np.log10(0.5 / 20e-6), abs=1.5)   # Hann: escalopeo <= 1.42 dB


def test_peak_frequency_range_and_edges():
    f = np.arange(0.0, 100.0, 1.0)
    y = -np.abs(f - 40.0)
    assert peak_frequency(f, y, 10, 30)[0] == 30.0          # máximo dentro del rango, en el borde
    with pytest.raises(ValueError):
        peak_frequency(f, y, 200, 300)


def test_nearest_line():
    f = np.array([0.0, 10.0, 20.0, 30.0])
    assert nearest_line(f, 14.0) == 1 and nearest_line(f, 16.0) == 2
    assert nearest_line(f, -5.0) == 0 and nearest_line(f, 99.0) == 3


# ------------------------------------------------------------------ eje logarítmico
def test_log_ticks_include_both_extremes():
    """Regresión: 10**log10(20) = 20.000000000000004 dejaba fuera la marca de 20 Hz."""
    from acoustic_meter.ui.display_logic import freq_label, log_freq_ticks
    major, minor = log_freq_ticks(np.log10(20.0), np.log10(20000.0))
    assert [freq_label(v) for v in major] == ["20", "50", "100", "200", "500", "1k", "2k",
                                              "5k", "10k", "20k"]
    assert all(freq_label(v) == "" for v in minor) and len(minor) == 18


def test_log_ticks_zoomed_range_and_labels():
    from acoustic_meter.ui.display_logic import freq_label, log_freq_ticks
    major, minor = log_freq_ticks(np.log10(900.0), np.log10(2100.0))
    assert [freq_label(v) for v in major] == ["1k", "2k"]
    assert len(minor) == 1                                  # 900 Hz


# ------------------------------------------------------------------ aviso de reinicio (auditoría #005)
def test_reset_notice_decisions():
    from acoustic_meter.ui.display_logic import reset_notice
    assert reset_notice(False, 100.0, "la ponderación en frecuencia")[0] == "none"      # parado
    acc, msg = reset_notice(True, 2.0, "la ponderación en frecuencia")
    assert acc == "status" and "reiniciaron" in msg
    acc, msg = reset_notice(True, 125.0, "la ponderación temporal")
    assert acc == "confirm" and "125 s" in msg and "L10/L50/L90" in msg
    assert reset_notice(True, 5.0, "x")[0] == "confirm" and reset_notice(True, 4.99, "x")[0] == "status"
