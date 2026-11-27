"""Analizador de espectro de banda angosta (Fase 2, ver docs/FASE2_arquitectura.md §4).

Entrada: señal ya calibrada en Pa. Salida: espectro unilateral de N/2+1 líneas.

Con X[k] = FFT(w * x) y las constantes de la ventana (sum_w, sum_w2, ENBW):

    P_k   = 2 |X_k|^2 / (sum_w)^2          potencia por línea (Pa^2)        [k != 0, N/2: sin el 2]
    S_k   = P_k / ENBW_Hz                  densidad espectral (Pa^2/Hz)  = 2|X|^2 / (fs sum_w2)
    RMS_k = sqrt(P_k)                      (Pa)
    A_k   = sqrt(2 P_k)                    amplitud pico de un tono (Pa)   [DC y Nyquist: = RMS]

La ponderación (A/C/Z) y la compensación de micrófono se aplican en potencia:

    P_k <- P_k * 10^{ (W(f_k) - C_mic(f_k)) / 10 }

Potencia total (Parseval):  mean(p^2) = sum_k S_k * df = (1/ENBW_bins) * sum_k P_k
(Ojo: sum_k P_k SIN dividir por ENBW sobreestima la potencia.)
"""
from __future__ import annotations

import numpy as np

from .detectors import P_REF
from .weighting import weighting_response_db
from .windows import get_window

SCALES = ("amplitude", "rms", "power", "psd", "asd")
_POWER_LIKE = {"power", "psd"}


class SpectrumAnalyzer:
    """Calcula espectros por cuadros con solape, en streaming (estado entre bloques)."""

    def __init__(self, fs: float, n_fft: int = 8192, window: str = "hann",
                 overlap: float = 0.5, scale: str = "rms", weighting: str = "Z",
                 mic_comp=None):
        if scale not in SCALES:
            raise ValueError(f"scale debe ser una de {SCALES}")
        if n_fft < 8 or n_fft % 2:
            raise ValueError("n_fft debe ser par y >= 8")
        if not 0.0 <= overlap < 1.0:
            raise ValueError("overlap debe estar en [0, 1)")
        self.fs, self.n_fft, self.scale = float(fs), int(n_fft), scale
        self.overlap = float(overlap)
        self.hop = max(1, int(round(self.n_fft * (1.0 - self.overlap))))
        self.window_name = window
        self._w, self.spec = get_window(window, self.n_fft)
        self.freqs = np.fft.rfftfreq(self.n_fft, 1.0 / self.fs)
        self.df = self.fs / self.n_fft
        self.enbw_hz = self.spec.enbw_bins * self.df

        # factor unilateral: 2 en líneas interiores, 1 en DC y Nyquist
        self._edge = np.full(len(self.freqs), 2.0)
        self._edge[0] = self._edge[-1] = 1.0
        self._interior = self._edge == 2.0

        # ganancia en potencia por línea: ponderación y compensación de micrófono
        gain_db = np.zeros(len(self.freqs))
        self._dc_gain_zero = False
        wk = weighting.upper()
        if wk != "Z":
            gain_db[1:] += weighting_response_db(self.freqs[1:], wk)
            self._dc_gain_zero = True                    # A y C anulan la continua
        if mic_comp is not None:
            gain_db -= np.asarray(mic_comp.offset_db(self.freqs), dtype=float)
        self._gain = 10.0 ** (gain_db / 10.0)
        if self._dc_gain_zero:
            self._gain[0] = 0.0
        self._buf = np.empty(0)

    # ---------------- núcleo ----------------
    def reset(self) -> None:
        self._buf = np.empty(0)

    def power(self, frame: np.ndarray) -> np.ndarray:
        """Potencia por línea P_k (Pa^2), ya con ponderación y compensación."""
        X = np.fft.rfft(frame * self._w)
        p = self._edge * np.abs(X) ** 2 / self.spec.sum_w ** 2
        return p * self._gain

    def to_scale(self, power: np.ndarray, scale: str | None = None) -> np.ndarray:
        """Convierte potencia por línea a la escala pedida (unidades lineales)."""
        scale = scale or self.scale
        if scale == "power":
            return power
        if scale == "psd":
            return power / self.enbw_hz
        if scale == "asd":
            return np.sqrt(power / self.enbw_hz)
        if scale == "rms":
            return np.sqrt(power)
        if scale == "amplitude":
            return np.sqrt(power) * np.where(self._interior, np.sqrt(2.0), 1.0)
        raise ValueError(f"scale desconocida: {scale}")

    def to_db(self, values: np.ndarray, scale: str | None = None) -> np.ndarray:
        """Nivel en dB re 20 µPa (o re 20 µPa/√Hz para PSD/ASD)."""
        scale = scale or self.scale
        v = np.maximum(values, 1e-60)
        if scale in _POWER_LIKE:
            return 10 * np.log10(v / P_REF ** 2)
        return 20 * np.log10(v / P_REF)

    def total_power(self, power: np.ndarray) -> float:
        """Presión cuadrática media total (Pa^2) por Parseval: sum(P_k)/ENBW_bins."""
        return float(np.sum(power) / self.spec.enbw_bins)

    def total_level_db(self, power: np.ndarray) -> float:
        return float(10 * np.log10(max(self.total_power(power), 1e-60) / P_REF ** 2))

    # ---------------- streaming ----------------
    def push(self, block: np.ndarray) -> list[np.ndarray]:
        """Agrega muestras y devuelve la lista de espectros (en la escala elegida)
        de todos los cuadros completos disponibles."""
        self._buf = np.concatenate([self._buf, np.asarray(block, dtype=float)])
        out, start, n = [], 0, self.n_fft
        while len(self._buf) - start >= n:
            frame = self._buf[start:start + n]
            out.append(self.to_scale(self.power(frame)))
            start += self.hop
        self._buf = self._buf[start:]
        return out

    def push_power(self, block: np.ndarray) -> list[np.ndarray]:
        """Como push(), pero devuelve potencia P_k (útil para promediar antes de escalar)."""
        self._buf = np.concatenate([self._buf, np.asarray(block, dtype=float)])
        out, start, n = [], 0, self.n_fft
        while len(self._buf) - start >= n:
            out.append(self.power(self._buf[start:start + n]))
            start += self.hop
        self._buf = self._buf[start:]
        return out
