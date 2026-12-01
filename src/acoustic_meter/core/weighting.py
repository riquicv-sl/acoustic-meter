"""Ponderaciones en frecuencia A, C y Z (IEC 61672-1).

Prototipos analógicos (polos reales):

    f1 = 20.598997 Hz   f2 = 107.65265 Hz
    f3 = 737.86223 Hz   f4 = 12194.217 Hz

    H_A(s) = K_A s^4 / [(s+w1)^2 (s+w2)(s+w3)(s+w4)^2]
    H_C(s) = K_C s^2 / [(s+w1)^2 (s+w4)^2]          w_i = 2*pi*f_i

K se fija para que la ganancia sea 0 dB a 1 kHz.

DISEÑO DIGITAL (auditoría #005, H-013). La transformada bilineal comprime el eje de
frecuencias: la respuesta digital en f equivale a la analógica en (fs/pi) tan(pi f/fs), y a
20 kHz con fs = 96 kHz eso son 23,4 kHz (error -2,10 dB; -0,53 y -1,11 dB a 12,5 y 16 kHz).
Para corregirlo se mantiene la estructura (polos reales, ceros en DC, secciones de 2º orden)
pero se AJUSTAN numéricamente por mínimos cuadrados, en dB:
  - las frecuencias de los polos reales (6 en A, 4 en C), y
  - la posición de los 2 ceros de alta frecuencia, que la bilineal fija en z = -1 (Nyquist);
sobre una rejilla logarítmica de 10 Hz a max(20 kHz, 0,4 fs) respecto a la respuesta analítica.
Los polos quedan reales y dentro del círculo unidad (estables). Para las tasas internas
habituales los coeficientes están incrustados (`_FITTED`); para otras tasas se calculan al
vuelo (~1 s) y se guardan en caché. Resultado a 96 kHz: error <= 0,032 dB entre 10 Hz y 20 kHz
(`design_bilinear_sos` conserva el diseño anterior para compararlo).
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy import optimize, signal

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


# ------------------------------------------------------------------------------------
#  Diseño digital
# ------------------------------------------------------------------------------------
def _analog_pole_freqs(kind: str) -> list[float]:
    return [F1, F1, F2, F3, F4, F4] if kind == "A" else [F1, F1, F4, F4]


def _normalize_1k(sos: np.ndarray, fs: float) -> np.ndarray:
    _, h = signal.sosfreqz(sos, worN=[F_REF], fs=fs)
    sos = sos.copy()
    sos[0, :3] /= np.abs(h[0])
    return sos


def design_bilinear_sos(kind: str, fs: float) -> np.ndarray:
    """Diseño clásico por transformada bilineal (sin corrección de alabeo)."""
    z, p, k = _analog_zpk(kind)
    zd, pd, kd = signal.bilinear_zpk(z, p, k, float(fs))
    return _normalize_1k(signal.zpk2sos(zd, pd, kd), fs)


def _sos_from_params(kind: str, fs: float, pole_f, hf_zeros) -> np.ndarray:
    n_dc = 4 if kind == "A" else 2
    _, pd, _ = signal.bilinear_zpk(np.zeros(n_dc), -2 * np.pi * np.asarray(pole_f, float), 1.0, fs)
    zd = np.concatenate([np.ones(n_dc), np.asarray(hf_zeros, dtype=float)])
    return _normalize_1k(signal.zpk2sos(zd, pd, 1.0), fs)


def fit_range_hz(fs: float) -> float:
    """Límite superior de la rejilla de ajuste: max(20 kHz, 0,4 fs), sin pasar de 0,46 fs."""
    return min(max(20000.0, 0.4 * fs), 0.46 * fs)


def _fit_params(kind: str, fs: float):
    fmax = fit_range_hz(fs)
    f = np.unique(np.concatenate([np.geomspace(10.0, fmax, 500), np.linspace(1000.0, fmax, 200)]))
    target = weighting_response_db(f, kind)
    p0 = np.array(_analog_pole_freqs(kind))
    n = len(p0)

    def unpack(x):
        return np.exp(x[:n]), -1.0 / (1.0 + np.exp(-x[n:n + 2]))      # ceros en (-1, 0)

    def resid(x):
        pf, hz = unpack(x)
        _, h = signal.sosfreqz(_sos_from_params(kind, fs, pf, hz), worN=f, fs=fs)
        return 20 * np.log10(np.abs(h)) - target

    x0 = np.concatenate([np.log(p0), [4.0, 4.0]])
    lo = np.concatenate([np.log(p0) - np.log(3.0), [-6.0, -6.0]])
    hi = np.concatenate([np.log(p0) + np.log(3.0), [14.0, 14.0]])
    r = optimize.least_squares(resid, x0, bounds=(lo, hi), method="trf", max_nfev=2000)
    pf, hz = unpack(r.x)
    return tuple(float(v) for v in pf), tuple(float(v) for v in hz)


# Parámetros ajustados (frecuencias de polo analógicas en Hz, ceros digitales de alta frecuencia)
_FITTED = {
    ('A', 88200): (
        (19.285679007620647, 22.018153779347063, 107.17755361422121, 740.1747556521761, 9740.550198467134, 14239.073833559578),
        (-0.0024726231566347765, -0.3310053197052857)),
    ('A', 96000): (
        (19.260219575317443, 22.047919910613725, 107.15860441901026, 740.290438521497, 14273.914618840874, 9844.25440515432),
        (-0.0024726231566347787, -0.32988776509969503)),
    ('A', 176400): (
        (19.17654466614546, 22.146635865092527, 107.0919543747508, 740.6956339825704, 14271.150594865903, 10336.751994674822),
        (-0.3220790673425984, -0.0024726232004330215)),
    ('A', 192000): (
        (19.174449522165137, 22.148995547874943, 107.09115565386541, 740.7017827576151, 10382.02667208777, 14250.637619968227),
        (-0.32111701346843874, -0.0024726231716914447)),
    ('C', 88200): (
        (21.1170773627232, 20.090949207575232, 14123.920470309016, 9817.811123028177),
        (-0.3300312577605287, -0.0024726231566347765)),
    ('C', 96000): (
        (21.1179152072554, 20.0901235468241, 9923.681579371145, 14159.17987464506),
        (-0.0024726231569308257, -0.32898990329363526)),
    ('C', 176400): (
        (20.595327142006468, 20.594654509913354, 12215.36068329078, 12215.360626261414),
        (-0.15094485587073572, -0.15094485634349353)),
    ('C', 192000): (
        (21.104341965971884, 20.103150678108406, 14144.33670388757, 10468.859420066334),
        (-0.32067024907499053, -0.0024726231566347765)),
}


@lru_cache(maxsize=32)
def _design_cached(kind: str, fs_key: float) -> np.ndarray:
    params = _FITTED.get((kind, int(fs_key))) if float(int(fs_key)) == fs_key else None
    if params is None:
        params = _fit_params(kind, fs_key)
    return _sos_from_params(kind, fs_key, *params)


def design_weighting_sos(kind: str, fs: float) -> np.ndarray:
    """SOS del filtro A o C a la tasa fs, con corrección de alabeo (ver cabecera del módulo)."""
    kind = kind.upper()
    if kind not in ("A", "C"):
        raise ValueError(f"Ponderación digital no definida: {kind}")
    return _design_cached(kind, float(fs)).copy()


class FrequencyWeighting:
    """Filtro de ponderación A/C/Z con estado (procesamiento por bloques)."""

    def __init__(self, kind: str, fs: float):
        self.kind = kind.upper()
        self.fs = float(fs)
        if self.kind == "Z":
            self.sos = None
            self._zi = None
            return
        self.sos = design_weighting_sos(self.kind, self.fs)
        sos = self.sos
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
