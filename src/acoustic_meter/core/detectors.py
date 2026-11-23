"""Detectores de nivel: calibración, ponderación temporal F/S/I y conversión a dB.

    L_p = 10 log10( p_rms^2 / p0^2 ),   p0 = 20 µPa

Ponderación temporal (IEC 61672-1): promedio exponencial de p^2(t)

    y[n] = y[n-1] + alpha (x[n]^2 - y[n-1]),   alpha = 1 - exp(-1/(fs*tau))

    Fast: tau = 125 ms | Slow: tau = 1 s | Impulse: subida 35 ms, caída 1.5 s
"""
from __future__ import annotations

import numpy as np
from scipy import signal

P_REF = 20e-6
TAU = {"F": 0.125, "S": 1.0}
IMPULSE_RISE, IMPULSE_DECAY = 0.035, 1.5


def level_db(mean_square, p_ref: float = P_REF):
    """Nivel (dB) a partir de presión cuadrática media (Pa²)."""
    return 10 * np.log10(np.maximum(mean_square, 1e-30) / p_ref ** 2)


class Calibration:
    """Convierte muestras (fracción de escala, FS=1) a Pa.

    A partir de un calibrador (p. ej. 94 dB SPL @ 1 kHz = 1 Pa rms):
        pa_per_fs = p_cal_rms / rms(x_cal)
    """

    def __init__(self, pa_per_fs: float = 1.0):
        self.pa_per_fs = float(pa_per_fs)

    @classmethod
    def from_calibrator(cls, samples, cal_level_db: float = 94.0):
        rms = float(np.sqrt(np.mean(np.square(samples))))
        if rms <= 0:
            raise ValueError("Señal de calibración vacía")
        p_rms = P_REF * 10 ** (cal_level_db / 20)
        return cls(p_rms / rms)

    @classmethod
    def from_sensitivity(cls, mv_per_pa: float, fs_volts: float = 1.0):
        """Sensibilidad del micrófono (mV/Pa) y tensión de plena escala (V)."""
        return cls(fs_volts / (mv_per_pa / 1000.0))

    def to_pa(self, x):
        return np.asarray(x, dtype=float) * self.pa_per_fs


class TimeWeighting:
    """Detector exponencial F, S o I con estado entre bloques. Entrada: Pa."""

    def __init__(self, mode: str, fs: float):
        self.mode = mode.upper()
        self.fs = float(fs)
        if self.mode in TAU:
            a = 1 - np.exp(-1 / (fs * TAU[self.mode]))
            self._b, self._a = [a], [1, -(1 - a)]
            self._zi = np.zeros(1)
        elif self.mode == "I":
            # Etapa 1: promedio exponencial de 35 ms (subida)
            a = 1 - np.exp(-1 / (fs * IMPULSE_RISE))
            self._b, self._a = [a], [1, -(1 - a)]
            self._zi = np.zeros(1)
            # Etapa 2: detector de pico con caída exponencial de 1.5 s (-2.9 dB/s)
            self._decay = np.exp(-1 / (fs * IMPULSE_DECAY))
        else:
            raise ValueError("Modo debe ser 'F', 'S' o 'I'")
        self._y = 0.0

    def reset(self) -> None:
        self._y = 0.0
        if self.mode in TAU or self.mode == "I":
            self._zi = np.zeros(1)

    def process(self, p: np.ndarray) -> np.ndarray:
        """Devuelve la presión cuadrática suavizada (Pa²) muestra a muestra."""
        x2 = np.square(np.asarray(p, dtype=float))
        if self.mode in TAU:
            y, self._zi = signal.lfilter(self._b, self._a, x2, zi=self._zi)
            self._y = float(y[-1]) if len(y) else self._y
            return y
        # Impulse: suavizado de 35 ms + retención de pico con caída de 1.5 s
        s, self._zi = signal.lfilter(self._b, self._a, x2, zi=self._zi)
        out = np.empty_like(s)
        y, d = self._y, self._decay
        for n, v in enumerate(s):
            y = v if v > y * d else y * d
            out[n] = y
        self._y = y
        return out

    def levels_db(self, p: np.ndarray) -> np.ndarray:
        return level_db(self.process(p))
