"""Parámetros estadísticos del nivel sonoro.

    L_eq = 10 log10( (1/N) * sum_i 10^(L_i/10) )
    L_N  = nivel superado el N % del tiempo = percentil (100 - N) de L(t)
    SEL  = L_eq + 10 log10(T / T0),  T0 = 1 s
"""
from __future__ import annotations

import numpy as np

from .detectors import level_db, P_REF


def leq_from_levels(levels_db) -> float:
    lv = np.asarray(levels_db, dtype=float)
    return float(10 * np.log10(np.mean(10 ** (lv / 10))))


class LevelStatistics:
    """Acumula la presión cuadrática y la serie L(t) (p. ej. Fast cada 125 ms)."""

    def __init__(self, fs: float, dt: float = 0.125):
        self.fs, self.dt = float(fs), float(dt)
        self._n_step = max(1, int(round(fs * dt)))
        self._sumsq, self._count = 0.0, 0
        self._peak = 0.0
        self._series: list[float] = []   # L(t) Fast muestreado cada dt
        self._lmax, self._lmin = -np.inf, np.inf
        self._sample_counter = 0

    def reset(self) -> None:
        self.__init__(self.fs, self.dt)

    def update(self, p_pa: np.ndarray, fast_ms: np.ndarray, peak_pa: float | None = None) -> None:
        """p_pa: señal ponderada (Pa) para Leq; fast_ms: Pa² suavizado F; peak: |p| C-pond."""
        p = np.asarray(p_pa, dtype=float)
        self._sumsq += float(np.dot(p, p))
        self._count += len(p)
        if peak_pa is not None:
            self._peak = max(self._peak, float(peak_pa))
        # Muestrear L_F(t) cada dt
        idx0 = (-self._sample_counter) % self._n_step
        picks = np.arange(idx0, len(fast_ms), self._n_step)
        if len(picks):
            lv = level_db(fast_ms[picks])
            self._series.extend(lv.tolist())
            self._lmax = max(self._lmax, float(lv.max()))
            self._lmin = min(self._lmin, float(lv.min()))
        self._sample_counter += len(p)

    @property
    def duration(self) -> float:
        return self._count / self.fs

    def leq(self) -> float:
        return float(level_db(self._sumsq / max(self._count, 1)))

    def sel(self) -> float:
        return self.leq() + 10 * np.log10(max(self.duration, 1e-12))

    def lpeak(self) -> float:
        return float(level_db(self._peak ** 2))

    def lmax(self) -> float:
        return self._lmax

    def lmin(self) -> float:
        return self._lmin

    def percentile(self, n: float) -> float:
        """L_N: nivel superado el N % del tiempo."""
        if not self._series:
            return float("nan")
        return float(np.percentile(self._series, 100 - n))

    def summary(self) -> dict:
        return {
            "Leq": self.leq(), "Lmax": self.lmax(), "Lmin": self.lmin(),
            "L10": self.percentile(10), "L50": self.percentile(50),
            "L90": self.percentile(90), "Lpeak": self.lpeak(), "SEL": self.sel(),
            "T": self.duration,
        }
