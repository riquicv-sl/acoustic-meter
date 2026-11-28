"""Sobremuestreo en streaming para procesar a >= 88.2 kHz.

Motivo: la transformada bilineal comprime el eje de frecuencias cerca de Nyquist
(alabeo). A 48 kHz la ponderación A se desvía en agudos y la banda de 20 kHz no
cabe. Subiendo la tasa interna x2 se aleja el alabeo de la banda audible y caben
todas las bandas hasta 20 kHz (IEC 61672-1 / IEC 61260-1).

Interpolador x L: inserción de ceros + FIR pasa-bajos de fase lineal (Kaiser),
con estado entre bloques. Ganancia L para conservar la amplitud. No crea
información sobre fs_in/2; solo traslada el alabeo fuera de la banda de interés.
"""
from __future__ import annotations

import numpy as np
from scipy import signal

MIN_INTERNAL_FS = 88000.0


def internal_rate(fs_in: float) -> tuple[int, float]:
    """(factor, fs_interna): factor 2 si fs_in < 88 kHz, si no 1 (sin remuestreo)."""
    factor = 1 if fs_in >= MIN_INTERNAL_FS else 2
    return factor, fs_in * factor


class StreamingUpsampler:
    """Interpolador entero L con FIR Kaiser (>= 90 dB de rechazo de imágenes)."""

    def __init__(self, factor: int = 2, n_taps: int = 255, beta: float = 9.0):
        self.factor = int(factor)
        if self.factor == 1:
            self._h = None
            return
        n_taps = n_taps | 1                              # impar -> fase lineal entera
        # Corte en el Nyquist original (1/L del Nyquist nuevo), un poco por debajo
        h = signal.firwin(n_taps, 0.95 / self.factor, window=("kaiser", beta))
        self._h = h * self.factor
        self._zi = np.zeros(len(h) - 1)
        self.delay = (n_taps - 1) / 2                    # muestras a la tasa nueva

    def response_db(self, freqs, fs_out: float) -> np.ndarray:
        """Respuesta en magnitud (dB) del interpolador para una señal de entrada de banda
        base; fs_out es la tasa de salida. La ganancia de banda de paso es 0 dB."""
        f = np.atleast_1d(np.asarray(freqs, dtype=float))
        if self._h is None:
            return np.zeros_like(f)
        h = self._h / self.factor
        _, resp = signal.freqz(h, worN=f, fs=fs_out)
        return 20 * np.log10(np.maximum(np.abs(resp), 1e-12))

    def reset(self) -> None:
        if self._h is not None:
            self._zi = np.zeros(len(self._h) - 1)

    def process(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        if self._h is None:
            return x
        up = np.zeros(len(x) * self.factor)
        up[:: self.factor] = x
        y, self._zi = signal.lfilter(self._h, 1.0, up, zi=self._zi)
        return y
