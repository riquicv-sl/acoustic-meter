"""Bandas de 1/1 y 1/3 de octava derivadas de la FFT (vista rápida, NO normativa).

Para una banda [f1, f2) se integra la densidad espectral con peso fraccionario en los bordes
(docs/FASE2_arquitectura.md §4.5):

    p2_banda = sum_k S_k * L_k ,   S_k = P_k / ENBW_Hz ,
    L_k = longitud (Hz) de la intersección entre [f_k - df/2, f_k + df/2] y [f1, f2)

Una banda con menos de `min_lines` líneas de FFT dentro de sus límites se devuelve como NaN
(resolución insuficiente). Las mediciones normadas (IEC 61260) usan OctaveFilterBank.
"""
from __future__ import annotations

import numpy as np

from .detectors import P_REF
from .octave import band_center_frequencies, band_edges


def fractional_octave_from_fft(power: np.ndarray, analyzer, fraction: int = 3,
                               f_min: float = 20.0, f_max: float = 20000.0,
                               min_lines: int = 3):
    """Devuelve (frecuencias nominales, frecuencias exactas, niveles dB re 20 µPa).

    power: espectro de potencia P_k (Pa²) ya promediado, tal como lo entrega
           SpectrumAnalyzer.power()/push_power() (con ponderación y compensación aplicadas).
    """
    exact, nominal = band_center_frequencies(fraction, f_min, f_max)
    lo, hi = band_edges(exact, fraction)
    nyq = analyzer.fs / 2
    keep = hi <= nyq
    exact, nominal, lo, hi = exact[keep], nominal[keep], lo[keep], hi[keep]

    psd = np.asarray(power, dtype=float) / analyzer.enbw_hz            # Pa²/Hz
    edge_lo = analyzer.freqs - analyzer.df / 2
    edge_hi = analyzer.freqs + analyzer.df / 2
    levels = np.full(len(exact), np.nan)
    for i, (f1, f2) in enumerate(zip(lo, hi)):
        overlap = np.clip(np.minimum(edge_hi, f2) - np.maximum(edge_lo, f1), 0.0, analyzer.df)
        n_lines = np.count_nonzero((analyzer.freqs >= f1) & (analyzer.freqs < f2))
        if n_lines < min_lines:
            continue
        p2 = float(np.sum(psd * overlap))
        levels[i] = 10 * np.log10(max(p2, 1e-60) / P_REF ** 2)
    return nominal, exact, levels
