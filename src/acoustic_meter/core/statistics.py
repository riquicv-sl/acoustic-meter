"""Parámetros estadísticos del nivel sonoro.

    L_eq = 10 log10( (1/N) * sum_i 10^(L_i/10) )
    L_N  = nivel superado el N % del tiempo = percentil (100 - N) de L(t)
    SEL  = L_eq + 10 log10(T / T0),  T0 = 1 s

Los percentiles se calculan sobre un HISTOGRAMA de clases de 0,1 dB (-20 ... 160 dB, 1800
contadores): memoria constante (14 KB) sea cual sea la duración, y coste de cada consulta
independiente del tiempo medido. L_N es el centro de la primera clase cuyo conteo acumulado
(de menor a mayor nivel) alcanza el (100 - N) % del total; coincide con el percentil de
rango más cercano (numpy 'inverted_cdf') con un error máximo de media clase (0,05 dB).
Niveles fuera de [-20, 160) dB se acumulan en las clases extremas y se cuentan en `n_clipped`.
"""
from __future__ import annotations

import numpy as np

from .detectors import level_db, P_REF


HIST_MIN_DB, HIST_MAX_DB, HIST_STEP_DB = -20.0, 160.0, 0.1
HIST_BINS = int(round((HIST_MAX_DB - HIST_MIN_DB) / HIST_STEP_DB))      # 1800


def leq_from_levels(levels_db) -> float:
    lv = np.asarray(levels_db, dtype=float)
    return float(10 * np.log10(np.mean(10 ** (lv / 10))))


class LevelStatistics:
    """Acumula la presión cuadrática y el histograma de L(t) (p. ej. Fast cada 125 ms)."""

    def __init__(self, fs: float, dt: float = 0.125):
        self.fs, self.dt = float(fs), float(dt)
        self._n_step = max(1, int(round(fs * dt)))
        self._sumsq, self._count = 0.0, 0
        self._peak = 0.0
        self._hist = np.zeros(HIST_BINS, dtype=np.int64)   # L(t) Fast muestreado cada dt
        self.n_samples = 0                # nº de niveles acumulados en el histograma
        self.n_clipped = 0                # niveles fuera de rango (acumulados en clases extremas)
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
            self._accumulate(lv)
            self._lmax = max(self._lmax, float(lv.max()))
            self._lmin = min(self._lmin, float(lv.min()))
        self._sample_counter += len(p)

    def _accumulate(self, lv: np.ndarray) -> None:
        raw = np.floor((lv - HIST_MIN_DB) / HIST_STEP_DB).astype(np.int64)
        self.n_clipped += int(np.count_nonzero((raw < 0) | (raw >= HIST_BINS)))
        np.add.at(self._hist, np.clip(raw, 0, HIST_BINS - 1), 1)
        self.n_samples += len(lv)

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
        if not 0.0 <= n <= 100.0:
            raise ValueError("n debe estar entre 0 y 100")
        if self.n_samples == 0:
            return float("nan")
        target = max((100.0 - n) / 100.0 * self.n_samples, 1e-9)   # q=0 -> primera clase con datos
        k = int(np.searchsorted(np.cumsum(self._hist), target, side="left"))
        return HIST_MIN_DB + (k + 0.5) * HIST_STEP_DB

    def summary(self) -> dict:
        return {
            "Leq": self.leq(), "Lmax": self.lmax(), "Lmin": self.lmin(),
            "L10": self.percentile(10), "L50": self.percentile(50),
            "L90": self.percentile(90), "Lpeak": self.lpeak(), "SEL": self.sel(),
            "T": self.duration,
        }
