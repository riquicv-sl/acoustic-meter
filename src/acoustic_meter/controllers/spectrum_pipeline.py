"""Cadena de análisis espectral para las vistas (sin Qt: se prueba con pytest).

    bloque (FS) -> Pa -> SpectrumAnalyzer (ventana, FFT, ponderación) -> SpectralAverager
                                                                     -> PeakHold
La retención de picos opera sobre el espectro promediado (la traza que se ve), de modo que
la traza de picos nunca queda por debajo de ella.
Cada cuadro completo produce un `SpectrumFrame` con el espectro promediado y el de picos
en dB. El nivel total usa Parseval (sum P_k / ENBW), no el máximo de la traza
(docs/FASE2_arquitectura.md §4.4).
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from acoustic_meter.core import (Calibration, PeakHold, SpectralAverager, SpectrumAnalyzer,
                                 overload_detected)

# Modos de promediado ofrecidos en la interfaz: nombre -> parámetros de SpectralAverager
AVERAGING_PRESETS = {
    "Rápido (125 ms)": dict(mode="exp", tau=0.125),
    "Lento (1 s)": dict(mode="exp", tau=1.0),
    "Lineal 16": dict(mode="linear", m=16),
    "Infinito": dict(mode="infinite"),
}
FFT_SIZES = (2048, 4096, 8192, 16384, 32768)
WINDOWS = ("hann", "flattop", "blackmanharris", "blackman", "hamming", "rectangular", "kaiser")


@dataclass(frozen=True)
class AnalysisSettings:
    n_fft: int = 8192
    window: str = "hann"
    overlap: float = 0.5
    weighting: str = "Z"
    averaging: str = "Rápido (125 ms)"
    peak_hold: str | None = None            # None | 'fast' | 'medium' | 'slow' | 'forever'
    scale: str = "rms"                      # escala de la traza: rms | amplitude | psd | asd


@dataclass(frozen=True)
class SpectrumFrame:
    freqs: np.ndarray                       # Hz (compartido entre cuadros; no modificar)
    avg_db: np.ndarray                      # dB re 20 uPa (o /raiz(Hz) para psd/asd)
    peak_db: np.ndarray | None
    total_db: float                         # nivel total ponderado (Parseval)
    overload: bool
    time_s: float                           # instante del final del cuadro desde el inicio


class SpectrumPipeline:
    def __init__(self, fs: float, calibration: Calibration | None = None,
                 settings: AnalysisSettings | None = None, mic_comp=None):
        self.fs = float(fs)
        self.calibration = calibration or Calibration(1.0)
        self.mic_comp = mic_comp
        self.settings = settings or AnalysisSettings()
        self._build()

    def _build(self) -> None:
        s = self.settings
        self.analyzer = SpectrumAnalyzer(self.fs, s.n_fft, s.window, s.overlap, s.scale,
                                         s.weighting, self.mic_comp)
        self.averager = SpectralAverager.for_analyzer(self.analyzer, **AVERAGING_PRESETS[s.averaging])
        self.peak = PeakHold.for_analyzer(self.analyzer, s.peak_hold) if s.peak_hold else None
        self._frames_done = 0
        self._overload_pending = False

    # ------------------------------------------------------------------ control
    def configure(self, **changes) -> None:
        """Cambia ajustes (reconstruye analizador y promediadores; reinicia el estado)."""
        self.settings = replace(self.settings, **changes)
        self._build()

    def set_calibration(self, calibration: Calibration) -> None:
        self.calibration = calibration

    def reset(self) -> None:
        self.analyzer.reset()
        self.averager.reset()
        if self.peak:
            self.peak.reset()
        self._frames_done = 0

    @property
    def hop_s(self) -> float:
        return self.analyzer.hop / self.fs

    # ------------------------------------------------------------------ proceso
    def push(self, block_fs: np.ndarray) -> list[SpectrumFrame]:
        """Procesa un bloque en fracción de plena escala; devuelve los cuadros completados."""
        if overload_detected(block_fs):
            self._overload_pending = True
        pa = self.calibration.to_pa(block_fs)
        frames = []
        for p in self.analyzer.push_power(pa):
            avg = self.averager.update(p)
            peak = self.peak.update(avg) if self.peak else None     # retiene la traza mostrada
            self._frames_done += 1
            frames.append(SpectrumFrame(
                freqs=self.analyzer.freqs,
                avg_db=self.analyzer.to_db(self.analyzer.to_scale(avg)),
                peak_db=None if peak is None else self.analyzer.to_db(self.analyzer.to_scale(peak)),
                total_db=self.analyzer.total_level_db(avg),
                overload=self._overload_pending,
                time_s=(self._frames_done - 1) * self.hop_s + self.analyzer.n_fft / self.fs,
            ))
            self._overload_pending = False
        return frames
