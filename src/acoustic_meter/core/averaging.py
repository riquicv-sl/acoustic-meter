"""Promediado espectral y retención de picos (Fase 2, ver docs/FASE2_arquitectura.md §5).

REGLA: se promedia siempre en el dominio de la POTENCIA (P_k o S_k, valores >= 0),
nunca en dB ni en amplitud. Promediar dB subestima el nivel de señales aleatorias.

Modos de SpectralAverager (m = nº de cuadros, H = avance entre cuadros en s):

    linear    P_n = (1/m) * sum_{j<m} P_{n-j}                  media móvil de m cuadros
    exp       P_n = a P + (1-a) P_{n-1},  a = 1 - exp(-H/tau)   promedio exponencial
    infinite  P_n = P_{n-1} + (P - P_{n-1}) / n                 media corrida desde el reinicio

Incertidumbre estadística de un espectro de ruido (cuadros independientes):
  - cada línea de la potencia promediada sigue una chi-cuadrado de 2K grados de libertad;
    su desviación típica en dB es  4.343 * sqrt(trigamma(K))  ~  4.34 / sqrt(K)
  - K efectivo:  linear -> m ;  exp -> (2 - a) / a ;  infinite -> n

PeakHold conserva el máximo por línea y lo hace decaer r dB/s (SpectraPLUS: Fast 32,
Medium 20, Slow 4, Forever sin caída):

    peak <- max( P, peak * 10^(-r H / 10) )
"""
from __future__ import annotations

from collections import deque

import numpy as np

MODES = ("linear", "exp", "infinite")
MAX_LINEAR_FRAMES = 1000            # igual que SpectraPLUS (1...1000)
_RESYNC_EVERY = 512                 # recalcula la suma móvil para acotar el error numérico

# Velocidades de caída de la retención de picos (dB/s), tomadas de SpectraPLUS (cap. 8)
PEAK_RATES = {"fast": 32.0, "medium": 20.0, "slow": 4.0, "forever": None}


class SpectralAverager:
    """Promediador de espectros de potencia con estado."""

    def __init__(self, mode: str = "exp", m: int = 8, tau: float = 0.125, hop_s: float = 0.0):
        if mode not in MODES:
            raise ValueError(f"mode debe ser uno de {MODES}")
        if mode == "linear" and not 1 <= int(m) <= MAX_LINEAR_FRAMES:
            raise ValueError(f"m debe estar entre 1 y {MAX_LINEAR_FRAMES}")
        if mode == "exp":
            if tau <= 0 or hop_s <= 0:
                raise ValueError("el modo 'exp' requiere tau > 0 y hop_s > 0")
        self.mode, self.m, self.tau, self.hop_s = mode, int(m), float(tau), float(hop_s)
        self.alpha = 1.0 - np.exp(-hop_s / tau) if mode == "exp" else None
        self.reset()

    @classmethod
    def for_analyzer(cls, analyzer, mode: str = "exp", m: int = 8, tau: float = 0.125):
        """Crea el promediador con el avance (hop) real de un SpectrumAnalyzer."""
        return cls(mode, m=m, tau=tau, hop_s=analyzer.hop / analyzer.fs)

    # ---------------- estado ----------------
    def reset(self) -> None:
        self.count = 0
        self._avg: np.ndarray | None = None
        self._queue: deque = deque()
        self._sum: np.ndarray | None = None

    @property
    def equivalent_frames(self) -> float:
        """K efectivo de promedios independientes (para estimar la incertidumbre)."""
        if self.mode == "linear":
            return float(min(self.count, self.m)) or 1.0
        if self.mode == "exp":
            return (2.0 - self.alpha) / self.alpha
        return float(self.count) or 1.0

    # ---------------- actualización ----------------
    def update(self, power: np.ndarray) -> np.ndarray:
        p = np.asarray(power, dtype=float)
        if self._avg is not None and p.shape != self._avg.shape:
            raise ValueError("la forma del espectro cambió; llame a reset()")
        self.count += 1

        if self.mode == "exp":
            self._avg = p.copy() if self._avg is None else self._avg + self.alpha * (p - self._avg)
        elif self.mode == "infinite":
            self._avg = p.copy() if self._avg is None else self._avg + (p - self._avg) / self.count
        else:  # linear
            if self._sum is None:
                self._sum = np.zeros_like(p)
            self._queue.append(p.copy())
            self._sum += p
            if len(self._queue) > self.m:
                self._sum -= self._queue.popleft()
            if self.count % _RESYNC_EVERY == 0:             # evita deriva por acumulación
                self._sum = np.sum(self._queue, axis=0)
            self._avg = self._sum / len(self._queue)
        return self._avg.copy()

    @property
    def value(self) -> np.ndarray | None:
        return None if self._avg is None else self._avg.copy()


class PeakHold:
    """Retención de picos por línea con caída exponencial en dB/s (None = sin caída)."""

    def __init__(self, rate_db_s: float | str | None = "medium", hop_s: float = 0.0):
        if isinstance(rate_db_s, str):
            if rate_db_s.lower() not in PEAK_RATES:
                raise ValueError(f"preset desconocido: {rate_db_s!r} ({', '.join(PEAK_RATES)})")
            rate_db_s = PEAK_RATES[rate_db_s.lower()]
        if rate_db_s is not None:
            if rate_db_s < 0:
                raise ValueError("rate_db_s no puede ser negativa")
            if hop_s <= 0:
                raise ValueError("hop_s debe ser > 0 cuando hay caída")
        self.rate_db_s, self.hop_s = rate_db_s, float(hop_s)
        self._decay = 1.0 if rate_db_s is None else 10.0 ** (-rate_db_s * hop_s / 10.0)
        self._peak: np.ndarray | None = None

    @classmethod
    def for_analyzer(cls, analyzer, rate_db_s: float | str | None = "medium"):
        return cls(rate_db_s, hop_s=analyzer.hop / analyzer.fs)

    def reset(self) -> None:
        self._peak = None

    def update(self, power: np.ndarray) -> np.ndarray:
        p = np.asarray(power, dtype=float)
        if self._peak is None:
            self._peak = p.copy()
        else:
            if p.shape != self._peak.shape:
                raise ValueError("la forma del espectro cambió; llame a reset()")
            self._peak = np.maximum(p, self._peak * self._decay)
        return self._peak.copy()

    @property
    def value(self) -> np.ndarray | None:
        return None if self._peak is None else self._peak.copy()
