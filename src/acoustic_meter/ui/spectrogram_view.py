"""Espectrograma (Vista, MVC): frecuencia (log) en X, tiempo en Y con lo más nuevo arriba.

Cada cuadro de FFT se remuestrea a columnas logarítmicas (LogResampler) y se guarda en un
búfer circular (SpectrogramBuffer). La imagen se redibuja como máximo cada ~40 ms y solo
si la pestaña es visible.
"""
from __future__ import annotations

import time

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QRectF
from PySide6.QtWidgets import (QHBoxLayout, QLabel, QPushButton, QSpinBox, QVBoxLayout, QWidget)

from acoustic_meter.controllers.spectrum_pipeline import SpectrumFrame
from acoustic_meter.ui.display_logic import LogResampler, SpectrogramBuffer
from acoustic_meter.ui.spectrum_view import F_MAX, F_MIN, FreqAxis

N_COLS = 512
MIN_REDRAW_S = 0.04


class SpectrogramView(QWidget):
    def __init__(self, seconds: float = 30.0, parent=None):
        super().__init__(parent)
        self.seconds = float(seconds)
        self._resampler: LogResampler | None = None
        self._buf: SpectrogramBuffer | None = None
        self._hop_s = 0.1
        self._last_draw = 0.0
        self._dirty = False

        self.spn_lo = QSpinBox(); self.spn_lo.setRange(-60, 190); self.spn_lo.setValue(20)
        self.spn_hi = QSpinBox(); self.spn_hi.setRange(-50, 200); self.spn_hi.setValue(100)
        for w in (self.spn_lo, self.spn_hi):
            w.setSuffix(" dB")
        self.btn_auto = QPushButton("Niveles automáticos")
        self.btn_clear = QPushButton("Borrar")
        bar = QHBoxLayout()
        bar.addWidget(QLabel("Mín")); bar.addWidget(self.spn_lo)
        bar.addWidget(QLabel("Máx")); bar.addWidget(self.spn_hi)
        bar.addWidget(self.btn_auto); bar.addWidget(self.btn_clear); bar.addStretch(1)

        self.axis = FreqAxis(log=True)
        self.plot = pg.PlotWidget(background="#0e1117", axisItems={"bottom": self.axis})
        self.plot.setLabel("bottom", "Frecuencia (Hz)")
        self.plot.setLabel("left", "Tiempo atrás (s)")
        self.plot.invertY(True)                       # 0 s (lo más reciente) arriba
        self.plot.setMouseEnabled(x=False, y=False)
        self.image = pg.ImageItem()
        lut = pg.colormap.get("inferno").getLookupTable(0.0, 1.0, 256)
        self.image.setLookupTable(lut)
        self.plot.addItem(self.image)

        lay = QVBoxLayout(self); lay.setContentsMargins(4, 4, 4, 4)
        lay.addLayout(bar); lay.addWidget(self.plot, 1)

        self.btn_auto.clicked.connect(self.auto_levels)
        self.btn_clear.clicked.connect(self.clear)
        self.spn_lo.valueChanged.connect(self._mark_dirty)
        self.spn_hi.valueChanged.connect(self._mark_dirty)

    # ------------------------------------------------------------------ configuración
    def configure(self, freqs: np.ndarray, hop_s: float) -> None:
        self._hop_s = float(hop_s)
        self._resampler = LogResampler(freqs, F_MIN, F_MAX, N_COLS)
        n_time = max(8, int(round(self.seconds / self._hop_s)))
        self._buf = SpectrogramBuffer(n_time, N_COLS)
        x0, x1 = np.log10(self._resampler.edges[0]), np.log10(self._resampler.edges[-1])
        self._rect = QRectF(x0, 0.0, x1 - x0, n_time * self._hop_s)
        self.plot.setXRange(x0, x1, padding=0)
        self.plot.setYRange(0, n_time * self._hop_s, padding=0)
        self._dirty = True
        self.redraw(force=True)

    def clear(self) -> None:
        if self._buf is not None:
            self._buf.clear()
            self._dirty = True
            self.redraw(force=True)

    # ------------------------------------------------------------------ datos
    def push_frame(self, frame: SpectrumFrame) -> None:
        if self._buf is None:
            return
        self._buf.push(self._resampler(frame.avg_db))
        self._dirty = True

    def redraw(self, force: bool = False) -> None:
        """Dibuja si hay datos nuevos y pasó el intervalo mínimo; la ventana lo llama por bloque."""
        if self._buf is None or not self._dirty:
            return
        now = time.monotonic()
        if not force and now - self._last_draw < MIN_REDRAW_S:
            return
        self._last_draw = now
        self._dirty = False
        img = self._buf.image(newest_first=True)             # (tiempo, frecuencia)
        self.image.setImage(img.T, autoLevels=False,
                            levels=(self.spn_lo.value(), self.spn_hi.value()))
        self.image.setRect(self._rect)

    def _mark_dirty(self) -> None:
        self._dirty = True
        self.redraw(force=True)

    def auto_levels(self) -> None:
        """Niveles a partir de los datos: percentil 5 (piso) y 99,5 (techo) de lo registrado."""
        if self._buf is None or self._buf.count == 0:
            return
        n = min(self._buf.count, self._buf.n_time)
        data = self._buf.image(newest_first=True)[:n]
        lo, hi = np.percentile(data, [5.0, 99.5])
        self.spn_lo.setValue(int(np.floor(lo)))
        self.spn_hi.setValue(int(np.ceil(max(hi, lo + 10))))
