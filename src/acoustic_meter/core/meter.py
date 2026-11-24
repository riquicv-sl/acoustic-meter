"""Sonómetro completo.

    entrada (fs_in) -> calibración (Pa) -> sobremuestreo a fs_int >= 88.2 kHz
        -> ponderación A/C/Z -> detector F/S/I -> estadística
                            \\-> (opcional) banco de octavas 1/1 ó 1/3
"""
from __future__ import annotations

import numpy as np

from .detectors import Calibration, TimeWeighting, level_db
from .octave import OctaveFilterBank
from .resampler import StreamingUpsampler, internal_rate
from .statistics import LevelStatistics
from .weighting import FrequencyWeighting


class SoundLevelMeter:
    """Procesa bloques de audio (fracción de plena escala) y entrega niveles."""

    def __init__(self, fs: float, weighting: str = "A", time_weighting: str = "F",
                 calibration: Calibration | None = None,
                 octave_fraction: int | None = None):
        self.fs_in = float(fs)
        factor, self.fs = internal_rate(self.fs_in)       # self.fs = tasa interna
        self.calibration = calibration or Calibration()
        self.upsampler = StreamingUpsampler(factor)
        self.freq_w = FrequencyWeighting(weighting, self.fs)
        self.peak_w = FrequencyWeighting("C", self.fs)    # Lpeak siempre con C
        self.time_w = TimeWeighting(time_weighting, self.fs)
        self.stats = LevelStatistics(self.fs)
        self.octave = (OctaveFilterBank(self.fs, octave_fraction)
                       if octave_fraction else None)

    def reset(self) -> None:
        self.upsampler.reset()
        self.freq_w.reset(); self.peak_w.reset()
        self.time_w.reset(); self.stats.reset()
        if self.octave:
            self.octave.reset()

    def process(self, block: np.ndarray) -> dict:
        """Devuelve el nivel instantáneo del bloque y los estadísticos acumulados."""
        pa = self.upsampler.process(self.calibration.to_pa(block))
        pw = self.freq_w.process(pa)
        ms = self.time_w.process(pw)
        peak = float(np.max(np.abs(self.peak_w.process(pa))))
        self.stats.update(pw, ms, peak)
        if self.octave:
            self.octave.process(pa)
        return {"L_inst": float(level_db(ms[-1])), "stats": self.stats.summary()}
