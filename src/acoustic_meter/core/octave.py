"""Banco de filtros de 1/1 y 1/3 de octava (IEC 61260-1, base 10).

    G = 10^(3/10)                      (razón de octava, base 10)
    f_m = 1000 * G^(x/b)               (frecuencias exactas, b = 1 ó 3)
    f_1 = f_m * G^(-1/(2b)),  f_2 = f_m * G^(+1/(2b))

Cada banda es un pasa-banda Butterworth (orden `order` por lado, 2*order polos).
Para mantener la estabilidad numérica en bandas graves, la señal se decima por
2 en etapas (filtro anti-alias + submuestreo, con estado entre bloques) y cada
banda se calcula a la tasa más baja que cumpla fs_etapa >= 5 * f_2.
"""
from __future__ import annotations

import numpy as np
from scipy import signal

G10 = 10.0 ** 0.3
F_REF = 1000.0
NOMINAL_THIRD = [
    20, 25, 31.5, 40, 50, 63, 80, 100, 125, 160, 200, 250, 315, 400, 500, 630,
    800, 1000, 1250, 1600, 2000, 2500, 3150, 4000, 5000, 6300, 8000, 10000,
    12500, 16000, 20000,
]
NOMINAL_OCTAVE = [31.5, 63, 125, 250, 500, 1000, 2000, 4000, 8000, 16000]


def band_center_frequencies(fraction: int, f_min: float = 20.0, f_max: float = 20000.0):
    """Devuelve (exactas, nominales) para fraction = 1 ó 3 dentro de [f_min, f_max]."""
    if fraction not in (1, 3):
        raise ValueError("fraction debe ser 1 ó 3")
    xs = np.arange(-30, 20)  # rango amplio de índices
    exact = F_REF * G10 ** (xs / fraction)
    nominal_all = NOMINAL_THIRD if fraction == 3 else NOMINAL_OCTAVE
    # Alinear nominales por índice: x=0 -> 1000 Hz
    idx0 = nominal_all.index(1000)
    exact_l, nom_l = [], []
    for x, fe in zip(xs, exact):
        i = idx0 + (x if fraction == 3 else x)
        if 0 <= i < len(nominal_all):
            fn = nominal_all[i]
            if f_min * 0.99 <= fn <= f_max * 1.01:
                exact_l.append(fe)
                nom_l.append(fn)
    return np.array(exact_l), np.array(nom_l)


def band_edges(fm, fraction: int):
    fm = np.asarray(fm, dtype=float)
    return fm * G10 ** (-1 / (2 * fraction)), fm * G10 ** (1 / (2 * fraction))


class OctaveFilterBank:
    """Analizador 1/1 ó 1/3 de octava en tiempo real con acumulación de Leq por banda."""

    def __init__(self, fs: float, fraction: int = 3, f_min: float = 20.0,
                 f_max: float = 20000.0, order: int = 3, max_stages: int = 9):
        self.fs = float(fs)
        self.fraction = fraction
        exact, nominal = band_center_frequencies(fraction, f_min, f_max)
        lo, hi = band_edges(exact, fraction)
        keep = hi < 0.9 * self.fs / 2           # descarta bandas que no caben
        self.fm, self.nominal = exact[keep], nominal[keep]
        self.f1, self.f2 = lo[keep], hi[keep]
        self.n_bands = len(self.fm)

        # Etapas de decimación
        self.stage_of = np.zeros(self.n_bands, dtype=int)
        for i, f2 in enumerate(self.f2):
            k = int(np.floor(np.log2(0.2 * self.fs / f2))) if f2 > 0 else 0
            self.stage_of[i] = int(np.clip(k, 0, max_stages))
        self.n_stages = int(self.stage_of.max()) + 1

        # Anti-alias entre etapas: Butterworth 8º orden, fc = 0.4 * Nyquist_k
        self._aa_sos = signal.butter(8, 0.4, output="sos")
        self._aa_zi = [np.zeros((self._aa_sos.shape[0], 2)) for _ in range(self.n_stages)]
        self._phase = [0] * self.n_stages

        # Pasa-bandas por banda
        self._sos, self._zi = [], []
        for i in range(self.n_bands):
            fs_k = self.fs / 2 ** self.stage_of[i]
            sos = signal.butter(order, [self.f1[i], self.f2[i]], btype="bandpass",
                                output="sos", fs=fs_k)
            self._sos.append(sos)
            self._zi.append(np.zeros((sos.shape[0], 2)))
        self.reset_accumulator()

    # ---- integración (Leq por banda) ----
    def reset_accumulator(self) -> None:
        self._sumsq = np.zeros(self.n_bands)
        self._count = np.zeros(self.n_bands)

    def reset(self) -> None:
        """Reinicia estados de filtros y acumuladores."""
        for i in range(self.n_bands):
            self._zi[i][:] = 0
        for k in range(self.n_stages):
            self._aa_zi[k][:] = 0
            self._phase[k] = 0
        self.reset_accumulator()

    def process(self, x: np.ndarray) -> None:
        """Filtra un bloque (en Pa) y acumula la energía de cada banda."""
        cur = np.asarray(x, dtype=float)
        for k in range(self.n_stages):
            for i in np.nonzero(self.stage_of == k)[0]:
                y, self._zi[i] = signal.sosfilt(self._sos[i], cur, zi=self._zi[i])
                self._sumsq[i] += float(np.dot(y, y))
                self._count[i] += len(y)
            if k < self.n_stages - 1:
                lp, self._aa_zi[k] = signal.sosfilt(self._aa_sos, cur, zi=self._aa_zi[k])
                off = (2 - self._phase[k] % 2) % 2
                self._phase[k] = (self._phase[k] + len(lp)) % 2
                cur = lp[off::2]

    def mean_square(self) -> np.ndarray:
        """Presión cuadrática media (Pa²) acumulada por banda."""
        return self._sumsq / np.maximum(self._count, 1)

    def leq_db(self, p_ref: float = 20e-6) -> np.ndarray:
        """Leq por banda (dB re 20 µPa) del periodo acumulado."""
        ms = self.mean_square()
        return 10 * np.log10(np.maximum(ms, 1e-30) / p_ref ** 2)

    def response_db(self, freqs) -> np.ndarray:
        """Respuesta en frecuencia (dB) de cada banda -> matriz (n_bands, n_freqs).

        Se evalúa el pasa-banda a su propia tasa; incluye la cadena de anti-alias.
        """
        f = np.atleast_1d(np.asarray(freqs, dtype=float))
        out = np.zeros((self.n_bands, len(f)))
        for i in range(self.n_bands):
            k = self.stage_of[i]
            h = np.ones(len(f), dtype=complex)
            for s in range(k):
                fs_s = self.fs / 2 ** s
                _, hs = signal.sosfreqz(self._aa_sos, worN=f, fs=fs_s)
                h *= hs
            _, hb = signal.sosfreqz(self._sos[i], worN=f, fs=self.fs / 2 ** k)
            out[i] = 20 * np.log10(np.maximum(np.abs(h * hb), 1e-12))
        return out
