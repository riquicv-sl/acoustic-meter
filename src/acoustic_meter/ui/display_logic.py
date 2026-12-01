"""Lógica de visualización sin Qt (se prueba con pytest; las vistas PySide6 solo dibujan).

- LogResampler:   líneas de FFT (eje lineal) -> columnas con espaciado logarítmico. Cada
                  columna toma el MÁXIMO de las líneas que contiene (no se pierden picos
                  estrechos en agudos) o interpola si no contiene ninguna (graves).
- SpectrogramBuffer: matriz circular tiempo x frecuencia en dB, sin copiar toda la matriz
                  por cuadro.
- peak_frequency: frecuencia del máximo con interpolación parabólica sobre log-magnitud.
- nearest_line:   línea de FFT más cercana a una frecuencia (cursor).
"""
from __future__ import annotations

import numpy as np

DB_FLOOR = -20.0            # nivel de relleno del espectrograma vacío (dB re 20 uPa)


class LogResampler:
    def __init__(self, freqs: np.ndarray, f_min: float = 20.0, f_max: float = 20000.0,
                 n_cols: int = 512):
        freqs = np.asarray(freqs, dtype=float)
        f_max = min(f_max, freqs[-1])
        if not 0 < f_min < f_max:
            raise ValueError("se requiere 0 < f_min < f_max")
        self.freqs = freqs
        self.edges = np.geomspace(f_min, f_max, n_cols + 1)
        self.centers = np.sqrt(self.edges[:-1] * self.edges[1:])      # centro geométrico
        lo = np.searchsorted(freqs, self.edges[:-1], side="left")
        hi = np.searchsorted(freqs, self.edges[1:], side="left")
        self._populated = hi > lo
        self._lo = int(lo[self._populated][0]) if self._populated.any() else 0
        self._hi = int(hi[self._populated][-1]) if self._populated.any() else 0
        self._starts = lo[self._populated] - self._lo
        self.n_cols = n_cols

    @property
    def log_centers(self) -> np.ndarray:
        return np.log10(self.centers)

    def __call__(self, values_db: np.ndarray) -> np.ndarray:
        v = np.asarray(values_db, dtype=float)
        out = np.interp(self.centers, self.freqs, v)                  # columnas sin líneas
        if self._populated.any():
            seg = v[self._lo:self._hi]
            out[self._populated] = np.maximum.reduceat(seg, self._starts)
        return out


class SpectrogramBuffer:
    """Matriz circular (n_time x n_cols) en dB; la fila más nueva se escribe en `head`."""

    def __init__(self, n_time: int, n_cols: int, fill: float = DB_FLOOR):
        self.n_time, self.n_cols, self.fill = int(n_time), int(n_cols), float(fill)
        self.clear()

    def clear(self) -> None:
        self._m = np.full((self.n_time, self.n_cols), self.fill, dtype=np.float32)
        self._head = 0
        self.count = 0

    def push(self, row_db: np.ndarray) -> None:
        row = np.asarray(row_db, dtype=np.float32)
        if row.shape != (self.n_cols,):
            raise ValueError(f"fila de {row.shape}, se esperaba ({self.n_cols},)")
        self._m[self._head] = row
        self._head = (self._head + 1) % self.n_time
        self.count += 1

    def image(self, newest_first: bool = True) -> np.ndarray:
        """Copia ordenada en el tiempo (n_time x n_cols). newest_first: fila 0 = más nueva."""
        ordered = np.concatenate([self._m[self._head:], self._m[:self._head]])   # antigua -> nueva
        return ordered[::-1] if newest_first else ordered


def peak_frequency(freqs: np.ndarray, level_db: np.ndarray, f_min: float = 0.0,
                   f_max: float = np.inf) -> tuple[float, float]:
    """(frecuencia, nivel) del máximo en [f_min, f_max]; parábola sobre los 3 puntos en dB."""
    freqs = np.asarray(freqs, dtype=float)
    y = np.asarray(level_db, dtype=float)
    sel = np.flatnonzero((freqs >= f_min) & (freqs <= f_max))
    if sel.size == 0:
        raise ValueError("rango de frecuencias sin líneas")
    k = int(sel[np.argmax(y[sel])])
    if k == 0 or k == len(y) - 1:
        return float(freqs[k]), float(y[k])
    a, b, c = y[k - 1], y[k], y[k + 1]
    den = a - 2 * b + c
    d = 0.0 if den == 0 else 0.5 * (a - c) / den                      # desplazamiento en bins
    d = float(np.clip(d, -0.5, 0.5))
    df = freqs[1] - freqs[0]
    return float(freqs[k] + d * df), float(b - 0.25 * (a - c) * d)


def nearest_line(freqs: np.ndarray, f: float) -> int:
    freqs = np.asarray(freqs, dtype=float)
    i = int(np.searchsorted(freqs, f))
    lo, hi = max(i - 1, 0), min(i, len(freqs) - 1)
    return lo if abs(f - freqs[lo]) <= abs(freqs[hi] - f) else hi


# ------------------------------------------------------------------ marcas del eje logarítmico
MAJOR_TICKS = (20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000)
MINOR_TICKS = (30, 40, 60, 70, 80, 90, 300, 400, 600, 700, 800, 900,
               3000, 4000, 6000, 7000, 8000, 9000)


def log_freq_ticks(min_x: float, max_x: float) -> tuple[list[float], list[float]]:
    """Marcas (mayores, menores) en coordenadas log10(f) dentro de [min_x, max_x].
    Tolera el error de coma flotante en los extremos (10**log10(20) = 20.000000000000004)."""
    lo, hi = 10 ** min_x * (1 - 1e-9), 10 ** max_x * (1 + 1e-9)
    return ([float(np.log10(f)) for f in MAJOR_TICKS if lo <= f <= hi],
            [float(np.log10(f)) for f in MINOR_TICKS if lo <= f <= hi])


def freq_label(x_log: float) -> str:
    """Rótulo de una marca mayor ('' para menores): 20, 100, 1k, 20k."""
    f = round(10 ** x_log, 3)
    if not any(abs(f - m) < 1e-6 * m for m in MAJOR_TICKS):
        return ""
    return f"{f / 1000:g}k" if f >= 1000 else f"{f:g}"


# ------------------------------------------------------------------ aviso de reinicio de estadísticos
CONFIRM_AFTER_S = 5.0


def reset_notice(running: bool, elapsed_s: float, what: str,
                 threshold_s: float = CONFIRM_AFTER_S) -> tuple[str, str]:
    """Decide cómo avisar de que cambiar un ajuste del sonómetro reinicia los estadísticos.

    Devuelve (accion, mensaje): 'none' (parado: no hay nada que perder), 'status' (mensaje en la
    barra de estado) o 'confirm' (diálogo con opción de cancelar, si hay >= threshold_s acumulados).
    Cambiar la ponderación o la constante de tiempo crea un medidor nuevo: Leq, Lmax, Lmin,
    L10/L50/L90, Lpeak y SEL vuelven a cero, y también el promedio y los picos del espectro.
    """
    if not running:
        return "none", ""
    if elapsed_s >= threshold_s:
        return "confirm", (f"Cambiar {what} reinicia los estadísticos de la medición "
                           f"(Leq, Lmax, Lmin, L10/L50/L90, Lpeak, SEL) y el promedio del espectro. "
                           f"Se perderán {elapsed_s:.0f} s acumulados. ¿Continuar?")
    return "status", f"Se cambió {what}: los estadísticos se reiniciaron."
