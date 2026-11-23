"""Sonómetro completo: calibración -> ponderación A/C/Z -> detector F/S/I -> estadística."""
from __future__ import annotations

import numpy as np

from .detectors import Calibration, TimeWeighting, level_db
from .statistics import LevelStatistics
from .weighting import FrequencyWeighting


class SoundLevelMeter:
    """Procesa bloques de audio (fracción de plena escala) y entrega niveles."""

    def __init__(self, fs: float, weighting: str = "A", time_weighting: str = "F",
                 calibration: Calibration | None = None):
        self.fs = float(fs)
        self.calibration = calibration or Calibration()
        self.freq_w = FrequencyWeighting(weighting, fs)
        self.peak_w = FrequencyWeighting("C", fs)   # Lpeak siempre con C (IEC 61672)
        self.time_w = TimeWeighting(time_weighting, fs)
        self.stats = LevelStatistics(fs)

    def reset(self) -> None:
        self.freq_w.reset(); self.peak_w.reset()
        self.time_w.reset(); self.stats.reset()

    def process(self, block: np.ndarray) -> dict:
        """Devuelve el nivel instantáneo del bloque y los estadísticos acumulados."""
        pa = self.calibration.to_pa(block)
        pw = self.freq_w.process(pa)
        ms = self.time_w.process(pw)
        peak = float(np.max(np.abs(self.peak_w.process(pa))))
        self.stats.update(pw, ms, peak)
        return {"L_inst": float(level_db(ms[-1])), "stats": self.stats.summary()}
