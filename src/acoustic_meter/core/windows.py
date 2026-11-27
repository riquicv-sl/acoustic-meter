"""Ventanas FFT y sus constantes (Fase 2, ver docs/FASE2_arquitectura.md §2.3 y §4.1).

Para una ventana w[n] de N muestras (periódica, apropiada para análisis espectral):

    CG        = (1/N) * sum(w)                     ganancia coherente
    ENBW_bins = N * sum(w^2) / (sum(w))^2          ancho de banda equivalente de ruido
    escalopeo = -20 log10( |W(0.5)| / |W(0)| )     pérdida de amplitud de un tono a medio bin

con W(d) = sum_n w[n] exp(-j 2 pi d n / N). Todas las constantes se calculan
numéricamente a partir de la ventana real (no se tabulan a mano).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy import signal

KAISER_BETA = 14.0

# nombre canónico -> argumento de scipy.signal.windows.get_window
_SCIPY = {
    "rectangular": "boxcar",
    "hann": "hann",
    "hamming": "hamming",
    "blackman": "blackman",
    "blackmanharris": "blackmanharris",
    "flattop": "flattop",
    "bartlett": "bartlett",
    "parzen": "parzen",
    "kaiser": ("kaiser", KAISER_BETA),
}
# alias con los nombres usados por SpectraPLUS y otros programas
_ALIASES = {
    "uniform": "rectangular", "flat": "rectangular", "rect": "rectangular",
    "hanning": "hann", "flat top": "flattop", "flat-top": "flattop",
    "blackman-harris": "blackmanharris", "blackman harris": "blackmanharris",
}

AVAILABLE = tuple(_SCIPY)


@dataclass(frozen=True)
class WindowSpec:
    name: str
    n: int
    cg: float          # ganancia coherente
    enbw_bins: float   # ENBW en bins
    scallop_db: float  # escalopeo a medio bin (dB, positivo)
    sum_w: float       # sum(w)
    sum_w2: float      # sum(w^2)


def canonical_name(name: str) -> str:
    key = name.strip().lower()
    key = _ALIASES.get(key, key)
    if key not in _SCIPY:
        raise ValueError(f"Ventana desconocida: {name!r}. Disponibles: {', '.join(AVAILABLE)}")
    return key


@lru_cache(maxsize=64)
def _build(name: str, n: int) -> tuple[np.ndarray, WindowSpec]:
    w = signal.windows.get_window(_SCIPY[name], n, fftbins=True).astype(float)
    s1, s2 = float(w.sum()), float(np.sum(w * w))
    k = np.arange(n)
    w_half = abs(np.sum(w * np.exp(-1j * np.pi * k / n)))      # |W(0.5)|
    spec = WindowSpec(
        name=name, n=n, cg=s1 / n, enbw_bins=n * s2 / s1 ** 2,
        scallop_db=float(-20 * np.log10(w_half / s1)), sum_w=s1, sum_w2=s2,
    )
    w.setflags(write=False)                                     # evita modificar la caché
    return w, spec


def get_window(name: str, n: int) -> tuple[np.ndarray, WindowSpec]:
    """Devuelve (ventana de solo lectura, constantes)."""
    if n < 8:
        raise ValueError("n debe ser >= 8")
    return _build(canonical_name(name), int(n))
