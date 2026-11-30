"""Vista del espectro en tiempo real (Vista, MVC). Solo dibuja; el cálculo está en
controllers/spectrum_pipeline.py y la lógica de remuestreo en ui/display_logic.py.

Eje de frecuencia logarítmico: las coordenadas X son log10(f) y FreqAxis rotula 10**x con
las décadas habituales (20, 50, 100 ... 20k). En modo lineal se dibujan las líneas de FFT.
"""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (QComboBox, QHBoxLayout, QLabel, QSpinBox, QVBoxLayout, QWidget)

from acoustic_meter.controllers.spectrum_pipeline import SpectrumFrame
from acoustic_meter.ui.display_logic import (LogResampler, freq_label, log_freq_ticks,
                                             nearest_line, peak_frequency)

F_MIN, F_MAX = 20.0, 20000.0

UNITS = {"rms": "dB re 20 µPa", "amplitude": "dB re 20 µPa (pico)",
         "psd": "dB re (20 µPa)²/Hz", "asd": "dB re 20 µPa/√Hz"}


class FreqAxis(pg.AxisItem):
    """Eje inferior que rotula 10**x cuando las coordenadas X son log10(f)."""

    def __init__(self, log: bool = True):
        super().__init__(orientation="bottom")
        self.log = log

    def tickValues(self, minVal, maxVal, size):
        if not self.log:
            return super().tickValues(minVal, maxVal, size)
        major, minor = log_freq_ticks(minVal, maxVal)
        return [(1.0, major), (0.5, minor)]

    def tickStrings(self, values, scale, spacing):
        if not self.log:
            return super().tickStrings(values, scale, spacing)
        return [freq_label(v) for v in values]


class SpectrumView(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._log = True
        self._freqs: np.ndarray | None = None
        self._resampler: LogResampler | None = None
        self._last: SpectrumFrame | None = None
        self.unit = UNITS["rms"]

        # --- barra superior: lecturas y opciones ---
        self.lbl_total = QLabel("Total: -- dB")
        self.lbl_peak = QLabel("Pico: -- Hz")
        self.lbl_cursor = QLabel("Cursor: --")
        self.lbl_over = QLabel("")
        self.lbl_over.setStyleSheet("color:#ff5555; font-weight:700;")
        self.cmb_axis = QComboBox(); self.cmb_axis.addItems(["Frecuencia log", "Frecuencia lineal"])
        self.spn_min = QSpinBox(); self.spn_min.setRange(-60, 150); self.spn_min.setValue(0)
        self.spn_max = QSpinBox(); self.spn_max.setRange(-50, 200); self.spn_max.setValue(100)
        for w in (self.spn_min, self.spn_max):
            w.setSuffix(" dB")
        bar = QHBoxLayout()
        for w in (self.lbl_total, self.lbl_peak, self.lbl_cursor, self.lbl_over):
            bar.addWidget(w)
        bar.addStretch(1)
        for w in (QLabel("Y mín"), self.spn_min, QLabel("Y máx"), self.spn_max, self.cmb_axis):
            bar.addWidget(w)

        # --- gráfico ---
        self.axis = FreqAxis(log=True)
        self.plot = pg.PlotWidget(background="#0e1117", axisItems={"bottom": self.axis})
        self.plot.showGrid(x=True, y=True, alpha=0.25)
        self.plot.setLabel("bottom", "Frecuencia (Hz)")
        self.plot.setLabel("left", self.unit)
        self.plot.setMouseEnabled(x=True, y=False)
        self.curve = self.plot.plot(pen=pg.mkPen("#4cc9f0", width=1.5))
        self.peak_curve = self.plot.plot(pen=pg.mkPen("#ffb703", width=1))
        self.cursor_line = pg.InfiniteLine(angle=90, movable=False,
                                           pen=pg.mkPen("#8892a6", width=1, style=Qt.PenStyle.DashLine))
        self.plot.addItem(self.cursor_line)
        self._proxy = pg.SignalProxy(self.plot.scene().sigMouseMoved, rateLimit=30,
                                     slot=self._on_mouse)

        lay = QVBoxLayout(self); lay.setContentsMargins(4, 4, 4, 4)
        lay.addLayout(bar); lay.addWidget(self.plot, 1)

        self.cmb_axis.currentIndexChanged.connect(self._on_axis)
        self.spn_min.valueChanged.connect(self._apply_y)
        self.spn_max.valueChanged.connect(self._apply_y)
        self._over_timer = QTimer(self); self._over_timer.setSingleShot(True)
        self._over_timer.timeout.connect(lambda: self.lbl_over.setText(""))
        self._apply_y()
        self._apply_x()

    # ------------------------------------------------------------------ configuración
    def configure(self, freqs: np.ndarray, scale: str = "rms") -> None:
        """Nueva rejilla de frecuencias (cambio de tamaño de FFT) o de escala."""
        self._freqs = np.asarray(freqs)
        self._resampler = LogResampler(self._freqs, F_MIN, F_MAX, 1024)
        self.unit = UNITS.get(scale, UNITS["rms"])
        self.plot.setLabel("left", self.unit)
        self._last = None
        self.curve.setData([], [])
        self.peak_curve.setData([], [])

    def _apply_y(self) -> None:
        lo, hi = self.spn_min.value(), self.spn_max.value()
        if hi > lo:
            self.plot.setYRange(lo, hi, padding=0)

    def _apply_x(self) -> None:
        self.axis.log = self._log
        if self._log:
            self.plot.setXRange(np.log10(F_MIN), np.log10(F_MAX), padding=0)
            self.plot.getPlotItem().setDownsampling(auto=False)
        else:
            self.plot.setXRange(0, 20000, padding=0)
            self.plot.getPlotItem().setDownsampling(auto=True, mode="peak")
        self.axis.picture = None                  # fuerza el redibujado de las marcas
        self.axis.update()
        if self._last is not None:
            self._draw(self._last)

    def _on_axis(self, idx: int) -> None:
        self._log = idx == 0
        self._apply_x()

    # ------------------------------------------------------------------ datos
    def update_frame(self, frame: SpectrumFrame) -> None:
        self._last = frame
        self._draw(frame)
        self.lbl_total.setText(f"Total: {frame.total_db:.1f} dB")
        try:
            f, lev = peak_frequency(frame.freqs, frame.avg_db, F_MIN, F_MAX)
            self.lbl_peak.setText(f"Pico: {f:.1f} Hz  {lev:.1f} dB")
        except ValueError:
            pass
        if frame.overload:
            self.lbl_over.setText("● SOBRECARGA")
            self._over_timer.start(1500)

    def _draw(self, frame: SpectrumFrame) -> None:
        if self._log and self._resampler is not None:
            x = self._resampler.log_centers
            self.curve.setData(x, self._resampler(frame.avg_db))
            if frame.peak_db is not None:
                self.peak_curve.setData(x, self._resampler(frame.peak_db))
            else:
                self.peak_curve.setData([], [])
        else:
            self.curve.setData(frame.freqs, frame.avg_db)
            if frame.peak_db is not None:
                self.peak_curve.setData(frame.freqs, frame.peak_db)
            else:
                self.peak_curve.setData([], [])

    def _on_mouse(self, evt) -> None:
        if self._last is None:
            return
        pos = evt[0]
        if not self.plot.sceneBoundingRect().contains(pos):
            return
        x = self.plot.getPlotItem().vb.mapSceneToView(pos).x()
        f = 10 ** x if self._log else x
        k = nearest_line(self._last.freqs, f)           # valor de la línea de FFT, rotulado como tal
        self.cursor_line.setPos(np.log10(max(f, 1e-3)) if self._log else f)
        self.lbl_cursor.setText(f"Cursor: {self._last.freqs[k]:.1f} Hz  {self._last.avg_db[k]:.1f} dB")
