"""Ponderaciones en frecuencia A, C y Z (IEC 61672-1).

Prototipos analógicos (polos reales):

    f1 = 20.598997 Hz   f2 = 107.65265 Hz
    f3 = 737.86223 Hz   f4 = 12194.217 Hz

    H_A(s) = K_A s^4 / [(s+w1)^2 (s+w2)(s+w3)(s+w4)^2]
    H_C(s) = K_C s^2 / [(s+w1)^2 (s+w4)^2]          w_i = 2*pi*f_i

K se fija para que la ganancia sea 0 dB a 1 kHz. El filtro digital se obtiene
por transformada bilineal y se implementa en secciones de segundo orden (SOS).
"""
from __future__ import annotations

import numpy as np
from scipy import signal

F1, F2, F3, F4 = 20.598997, 107.65265, 737.86223, 12194.217
F_REF = 1000.0


def _analog_zpk(kind: str):
    w1, w2, w3, w4 = (2 * np.pi * f for f in (F1, F2, F3, F4))
    if kind == "A":
        z = [0.0] * 4
        p = [-w1, -w1, -w2, -w3, -w4, -w4]
    elif kind == "C":
        z = [0.0] * 2
        p = [-w1, -w1, -w4, -w4]
    else:
        raise ValueError(f"Ponderación analógica no definida: {kind}")
    return np.array(z, dtype=float), np.array(p, dtype=float), 1.0


def weighting_response_db(freqs, kind: str) -> np.ndarray:
    """Respuesta analítica (dB, normalizada a 0 dB en 1 kHz) de la ponderación."""
    f = np.atleast_1d(np.asarray(freqs, dtype=float))
    if kind.upper() == "Z":
        return np.zeros_like(f)
    z, p, k = _analog_zpk(kind.upper())

    def mag(freq):
        _, h = signal.freqs_zpk(z, p, k, worN=2 * np.pi * np.atleast_1d(freq))
        return np.abs(h)

    return 20 * np.log10(mag(f) / mag(F_REF)[0])


class FrequencyWeighting:
    """Filtro de ponderación A/C/Z con estado (procesamiento por bloques)."""

    def __init__(self, kind: str, fs: float):
        self.kind = kind.upper()
        self.fs = float(fs)
        if self.kind == "Z":
            self.sos = None
            self._zi = None
            return
        z, p, k = _analog_zpk(self.kind)
        zd, pd, kd = signal.bilinear_zpk(z, p, k, self.fs)
        sos = signal.zpk2sos(zd, pd, kd)
        # Normalizar a 0 dB a 1 kHz
        _, h = signal.sosfreqz(sos, worN=[F_REF], fs=self.fs)
        sos[0, :3] /= np.abs(h[0])
        self.sos = sos
        self._zi = np.zeros((sos.shape[0], 2))

    def reset(self) -> None:
        if self.sos is not None:
            self._zi = np.zeros((self.sos.shape[0], 2))

    def process(self, x: np.ndarray) -> np.ndarray:
        if self.sos is None:
            return np.asarray(x, dtype=float)
        y, self._zi = signal.sosfilt(self.sos, x, zi=self._zi)
        return y

    def response_db(self, freqs) -> np.ndarray:
        """Respuesta del filtro digital (dB) en las frecuencias dadas."""
        f = np.atleast_1d(np.asarray(freqs, dtype=float))
        if self.sos is None:
            return np.zeros_like(f)
        _, h = signal.sosfreqz(self.sos, worN=f, fs=self.fs)
        return 20 * np.log10(np.abs(h))
