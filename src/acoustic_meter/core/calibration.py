"""Calibración con calibrador acústico y compensación de micrófono (Fase 2, docs/FASE2_arquitectura.md §6).

Procedimiento (basado en SpectraPLUS cap. 8, con verificación adicional):

  1. Se registra el tono del calibrador (p. ej. 94 dB a 1 kHz, o 114 dB a 250 Hz).
  2. El RMS del tono se mide en BANDA ESTRECHA (FFT Flat-top, suma de líneas / ENBW), lo que
     rechaza ruido y zumbidos fuera de la banda del tono.
  3. Se mide por ventanas de 1 s y se exige estabilidad entre ventanas.
  4. Factor de calibración:     k = p_rms_cal / x_rms          [Pa por unidad de plena escala]
                                p_rms_cal = p0 * 10^((L_cal + corrección_presión) / 20)
  5. Desplazamiento dBFS -> SPL:   K = 20 log10(k / p0)         (L_SPL = L_dBFS + K)

Con la sensibilidad del micrófono S (mV/Pa) y la tensión de plena escala V_FS:  k = V_FS / (S/1000)
(ver detectors.Calibration.from_sensitivity).
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator

from .detectors import P_REF, Calibration
from .spectrum import SpectrumAnalyzer

FORMAT_VERSION = 1
OVERLOAD_THRESHOLD = 0.99          # fracción de plena escala


def overload_detected(block, threshold: float = OVERLOAD_THRESHOLD) -> int:
    """Número de muestras con |x| >= threshold (sobrecarga / recorte)."""
    return int(np.count_nonzero(np.abs(np.asarray(block)) >= threshold))


# =====================================================================================
#  Calibración con calibrador
# =====================================================================================
@dataclass(frozen=True)
class CalibrationResult:
    accepted: bool
    reason: str                    # "" si se aceptó; motivo del rechazo en otro caso
    pa_per_fs: float               # k (Pa por plena escala)
    spl_offset_db: float           # K = 20 log10(k / p0)
    level_db: float                # nivel nominal del calibrador (sin corrección)
    pressure_correction_db: float
    freq_hz: float                 # frecuencia nominal del calibrador
    stability_db: float            # máx. desviación entre ventanas de 1 s respecto a la mediana
    snr_db: float                  # potencia del tono / potencia fuera de la banda del tono
    rms_fs: float                  # RMS del tono (plena escala = 1) promediado en energía
    n_windows: int

    def to_calibration(self) -> Calibration:
        if not self.accepted:
            raise ValueError(f"Calibración rechazada: {self.reason}")
        return Calibration(self.pa_per_fs)

    def to_dict(self) -> dict:
        return asdict(self)


def _tone_band_power(an: SpectrumAnalyzer, frame: np.ndarray, f0: float, half_bins: int):
    """(potencia del tono, potencia total, frecuencia del pico) en FS^2, por Parseval."""
    p = an.power(frame)
    k0 = int(np.argmax(p[1:]) + 1)
    lo, hi = max(1, k0 - half_bins), min(len(p), k0 + half_bins + 1)
    tone = float(np.sum(p[lo:hi]) / an.spec.enbw_bins)
    total = float(np.sum(p[1:]) / an.spec.enbw_bins)           # sin la continua
    return tone, total, float(an.freqs[k0])


def measure_calibrator(samples, fs: float, cal_level_db: float = 94.0, cal_freq: float = 1000.0,
                       pressure_correction_db: float = 0.0, window_s: float = 1.0,
                       max_dev_db: float = 0.05, min_snr_db: float = 15.0,
                       freq_tol: float = 0.03, min_level_dbfs: float = -60.0) -> CalibrationResult:
    """Calcula el factor de calibración a partir del registro del tono del calibrador.

    samples: muestras en fracción de plena escala (-1..1). Se necesitan >= 2 ventanas.
    El resultado trae `accepted=False` y un motivo si alguna comprobación falla.
    """
    x = np.asarray(samples, dtype=float)
    n = int(round(window_s * fs)) // 2 * 2
    n_win = len(x) // n
    if n_win < 2:
        raise ValueError(f"registro demasiado corto: se necesitan >= {2 * window_s:g} s")

    def reject(reason, **kw):
        base = dict(pa_per_fs=0.0, spl_offset_db=0.0, level_db=cal_level_db,
                    pressure_correction_db=pressure_correction_db, freq_hz=cal_freq,
                    stability_db=float("nan"), snr_db=float("nan"), rms_fs=0.0, n_windows=n_win)
        base.update(kw)
        return CalibrationResult(False, reason, **base)

    if overload_detected(x):
        return reject("sobrecarga: hay muestras en plena escala; reduzca la ganancia de entrada")

    an = SpectrumAnalyzer(fs, n, "flattop", overlap=0.0)
    half = 6                                                    # lóbulo principal del Flat-top
    tones, totals, peaks = [], [], []
    for i in range(n_win):
        t, tot, fpk = _tone_band_power(an, x[i * n:(i + 1) * n], cal_freq, half)
        tones.append(t); totals.append(tot); peaks.append(fpk)

    f_med = float(np.median(peaks))
    if abs(f_med - cal_freq) > freq_tol * cal_freq:
        return reject(f"no se detecta el tono del calibrador a {cal_freq:g} Hz "
                      f"(pico en {f_med:.1f} Hz)")

    tone_p = float(np.mean(tones))
    rms = float(np.sqrt(tone_p))
    if 20 * np.log10(max(rms, 1e-12)) < min_level_dbfs:
        return reject(f"señal demasiado baja ({20 * np.log10(max(rms, 1e-12)):.1f} dBFS); "
                      "aumente la ganancia de entrada")

    noise_p = max(float(np.mean(totals)) - tone_p, 1e-30)
    snr = float(10 * np.log10(tone_p / noise_p))
    levels = 10 * np.log10(np.maximum(tones, 1e-30))
    dev = float(np.max(np.abs(levels - np.median(levels))))

    k = P_REF * 10 ** ((cal_level_db + pressure_correction_db) / 20) / rms
    common = dict(pa_per_fs=k, spl_offset_db=float(20 * np.log10(k / P_REF)),
                  level_db=cal_level_db, pressure_correction_db=pressure_correction_db,
                  freq_hz=cal_freq, stability_db=dev, snr_db=snr, rms_fs=rms, n_windows=n_win)
    if snr < min_snr_db:
        return CalibrationResult(False, f"relación señal/ruido insuficiente ({snr:.1f} dB < "
                                        f"{min_snr_db:g} dB)", **common)
    if dev > max_dev_db:
        return CalibrationResult(False, f"falta de estabilidad: el nivel varía {dev:.3f} dB entre "
                                        f"ventanas (máx. {max_dev_db:g} dB)", **common)
    return CalibrationResult(True, "", **common)


def save_calibration(path, result: CalibrationResult, device: str | None = None,
                     timestamp: str | None = None) -> None:
    """Guarda la calibración aceptada en un archivo JSON de sesión."""
    if not result.accepted:
        raise ValueError("no se guarda una calibración rechazada")
    data = {"format": FORMAT_VERSION, "device": device,
            "timestamp": timestamp or datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "calibration": result.to_dict()}
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def load_calibration(path) -> CalibrationResult:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("format") != FORMAT_VERSION:
            raise ValueError(f"versión de formato no soportada: {data.get('format')!r}")
        r = CalibrationResult(**data["calibration"])
    except (KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError(f"archivo de calibración inválido: {exc}") from exc
    if not r.accepted or not np.isfinite(r.pa_per_fs) or r.pa_per_fs <= 0:
        raise ValueError("el archivo no contiene una calibración válida")
    return r


# =====================================================================================
#  Compensación de micrófono
# =====================================================================================
class MicCompensation:
    """Curva de compensación de micrófono: offset en dB que se RESTA del espectro.

    Formato de archivo (compatible con SpectraPLUS .MIC): dos columnas, frecuencia (Hz) y
    offset (dB), separadas por tabulador o espacios; frecuencias crecientes; mínimo 3 pares.
    Las líneas que empiezan con ';' son comentarios; la primera puede ser la leyenda.
    Un comentario ';SPLINE OFF' desactiva la interpolación suave (se usa interpolación lineal).

    Interpolación: PCHIP sobre log10(f) (monótona, sin sobreoscilación). Fuera del rango de la
    tabla se mantiene el valor del extremo (no se extrapola).
    """

    def __init__(self, freqs, offsets_db, legend: str = "", smooth: bool = True):
        f = np.asarray(freqs, dtype=float)
        o = np.asarray(offsets_db, dtype=float)
        if f.shape != o.shape or f.ndim != 1:
            raise ValueError("freqs y offsets_db deben ser vectores de igual longitud")
        if len(f) < 3:
            raise ValueError("se requieren al menos 3 pares frecuencia/offset")
        if not (np.all(np.isfinite(f)) and np.all(np.isfinite(o))):
            raise ValueError("hay valores no finitos")
        if np.any(f <= 0) or np.any(np.diff(f) <= 0):
            raise ValueError("las frecuencias deben ser > 0 y estrictamente crecientes")
        self.freqs, self.offsets, self.legend, self.smooth = f, o, legend, bool(smooth)
        self._logf = np.log10(f)
        self._pchip = PchipInterpolator(self._logf, o)

    # ---------------- evaluación ----------------
    def offset_db(self, freqs) -> np.ndarray:
        f = np.asarray(freqs, dtype=float)
        pos = f > 0                                           # f = 0 (continua) -> offset del 1er punto
        lf = np.log10(np.where(pos, f, self.freqs[0]))
        lf = np.clip(lf, self._logf[0], self._logf[-1])       # mantiene el extremo fuera de rango
        out = self._pchip(lf) if self.smooth else np.interp(lf, self._logf, self.offsets)
        return np.asarray(out, dtype=float)

    # ---------------- archivos ----------------
    @classmethod
    def from_file(cls, path) -> "MicCompensation":
        legend, smooth, f, o = "", True, [], []
        lines = Path(path).read_text(encoding="utf-8-sig").splitlines()
        for n, raw in enumerate(lines, 1):
            line = raw.strip()
            if not line:
                continue
            if line.startswith(";"):
                text = line[1:].strip()
                if text.upper() == "SPLINE OFF":
                    smooth = False
                elif not legend and not f and n == 1:
                    legend = text
                continue
            tokens = re.split(r"[\t ]+", line)
            if len(tokens) < 2:
                raise ValueError(f"línea {n}: se esperaban dos columnas (Hz y dB): {raw!r}")
            try:
                f.append(float(tokens[0].replace(",", ".")))
                o.append(float(tokens[1].replace(",", ".")))
            except ValueError as exc:
                raise ValueError(f"línea {n}: valor numérico inválido: {raw!r}") from exc
        return cls(f, o, legend=legend, smooth=smooth)

    def write(self, path) -> None:
        rows = [f"; {self.legend}" if self.legend else "; compensación de micrófono"]
        if not self.smooth:
            rows.append(";SPLINE OFF")
        rows += [f"{fr:.6g}\t{of:.4f}" for fr, of in zip(self.freqs, self.offsets)]
        Path(path).write_text("\n".join(rows) + "\n", encoding="utf-8")
