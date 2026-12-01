"""Ventana principal (Vista, MVC): forma de onda + lecturas del sonómetro."""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QComboBox, QDockWidget, QGridLayout, QLabel, QMainWindow,
                               QMessageBox, QPushButton, QTabWidget, QToolBar, QWidget)

from acoustic_meter.ui.analysis_panel import AnalysisPanel
from acoustic_meter.ui.display_logic import reset_notice
from acoustic_meter.ui.spectrogram_view import SpectrogramView
from acoustic_meter.ui.spectrum_view import SpectrumView

DARK_QSS = """
QMainWindow, QDockWidget, QWidget { background:#14181f; color:#d8dee9;
    font-family:'Segoe UI','Inter',sans-serif; font-size:13px; }
QPushButton { background:#2b3442; border:1px solid #3b475a; padding:6px 14px; border-radius:4px; }
QPushButton:hover { background:#36425a; }
QLabel#big { font-size:34px; font-weight:600; color:#4cc9f0; }
QTabWidget::pane { border:1px solid #2b3442; }
QTabBar::tab { background:#1b212b; padding:6px 16px; border:1px solid #2b3442; }
QTabBar::tab:selected { background:#2b3442; color:#4cc9f0; }
QComboBox, QSpinBox, QDoubleSpinBox { background:#1b212b; border:1px solid #3b475a; padding:3px 6px; }
"""


class MainWindow(QMainWindow):
    """La vista solo emite señales y muestra datos; no contiene lógica DSP."""

    start_requested = Signal(object)   # device id
    stop_requested = Signal()
    weighting_changed = Signal(str)
    time_weighting_changed = Signal(str)
    calibrate_requested = Signal()
    analysis_changed = Signal(dict)
    reset_requested = Signal()

    WAVE_SECONDS = 2.0

    def __init__(self, devices: list[tuple[int, str]], fs: int = 48000):
        super().__init__()
        self.setWindowTitle("Acoustic Meter")
        self.resize(1100, 650)
        self.setStyleSheet(DARK_QSS)
        self.fs = fs
        self._wave = np.zeros(int(self.WAVE_SECONDS * fs), dtype=np.float32)

        # --- barra de herramientas ---
        tb = QToolBar("Control"); self.addToolBar(tb)
        self.cmb_dev = QComboBox()
        for idx, name in devices:
            self.cmb_dev.addItem(name, idx)
        self.cmb_w = QComboBox(); self.cmb_w.addItems(["A", "C", "Z"])
        self.cmb_t = QComboBox(); self.cmb_t.addItems(["F", "S", "I"])
        self.btn = QPushButton("▶ Iniciar"); self.btn.setCheckable(True)
        self.btn_cal = QPushButton("Calibrar…")
        for w in (self.cmb_dev, self.cmb_w, self.cmb_t, self.btn, self.btn_cal):
            tb.addWidget(w)
        self.btn_cal.clicked.connect(self.calibrate_requested)
        self.btn.toggled.connect(self._on_toggle)
        self._elapsed_s = 0.0                    # duración acumulada de la medición (s)
        self._reverting = False
        self._last_choice = {self.cmb_w: self.cmb_w.currentText(),
                             self.cmb_t: self.cmb_t.currentText()}
        self.cmb_w.currentTextChanged.connect(
            lambda t: self._guarded_change(self.cmb_w, "la ponderación en frecuencia",
                                           self.weighting_changed, t))
        self.cmb_t.currentTextChanged.connect(
            lambda t: self._guarded_change(self.cmb_t, "la ponderación temporal",
                                           self.time_weighting_changed, t))

        # --- forma de onda (pyqtgraph) ---
        self.plot = pg.PlotWidget(background="#0e1117")
        self.plot.setYRange(-1, 1); self.plot.showGrid(x=True, y=True, alpha=0.2)
        self.plot.setLabel("left", "Amplitud (FS)"); self.plot.setLabel("bottom", "Tiempo (s)")
        self.curve = self.plot.plot(pen=pg.mkPen("#4cc9f0", width=1))
        self.t_axis = np.linspace(-self.WAVE_SECONDS, 0, len(self._wave))

        # --- pestañas: forma de onda, espectro, espectrograma ---
        self.spectrum = SpectrumView()
        self.spectrogram = SpectrogramView()
        self.tabs = QTabWidget()
        self.tabs.addTab(self.plot, "Forma de onda")
        self.tabs.addTab(self.spectrum, "Espectro")
        self.tabs.addTab(self.spectrogram, "Espectrograma")
        self.tabs.currentChanged.connect(lambda _: self.spectrogram.redraw(force=True))
        self.setCentralWidget(self.tabs)

        # --- ajustes del análisis espectral (dock acoplable) ---
        self.analysis = AnalysisPanel()
        self.analysis.analysis_changed.connect(self.analysis_changed)
        self.analysis.reset_requested.connect(self.reset_requested)
        adock = QDockWidget("Análisis espectral", self); adock.setWidget(self.analysis)
        self.addDockWidget(Qt.RightDockWidgetArea, adock)

        # --- estado de calibración (permanente en la barra de estado) ---
        self.lbl_cal = QLabel()
        self.statusBar().addPermanentWidget(self.lbl_cal)
        self.set_calibration_status(None)

        # --- panel de lecturas (dock acoplable) ---
        panel = QWidget(); grid = QGridLayout(panel)
        self.lbl = {}
        for r, key in enumerate(("L_inst", "Leq", "Lmax", "Lmin", "L10", "L50", "L90")):
            name = QLabel(key); val = QLabel("--.-"); val.setObjectName("big" if r == 0 else "")
            grid.addWidget(name, r, 0); grid.addWidget(val, r, 1); self.lbl[key] = val
        dock = QDockWidget("Lecturas (dB)", self); dock.setWidget(panel)
        self.addDockWidget(Qt.RightDockWidgetArea, dock)

    def _guarded_change(self, combo, what: str, signal, text: str) -> None:
        """Avisa de que el cambio reinicia los estadísticos; permite cancelarlo si hay datos."""
        if self._reverting:
            return
        action, msg = reset_notice(self.btn.isChecked(), self._elapsed_s, what)
        if action == "confirm":
            answer = QMessageBox.question(
                self, "Reiniciar estadísticos", msg,
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No)
            if answer != QMessageBox.StandardButton.Yes:
                self._reverting = True                   # vuelve al valor anterior sin emitir
                combo.setCurrentText(self._last_choice[combo])
                self._reverting = False
                return
        elif action == "status":
            self.statusBar().showMessage(msg, 6000)
        self._last_choice[combo] = text
        signal.emit(text)

    def _on_toggle(self, on: bool):
        if on:
            self._elapsed_s = 0.0
        self.btn.setText("■ Detener" if on else "▶ Iniciar")
        (self.start_requested.emit(self.cmb_dev.currentData()) if on
         else self.stop_requested.emit())

    # --- slots llamados por el controlador ---
    def update_view(self, block: np.ndarray, result: dict) -> None:
        n = len(block)
        self._wave = np.roll(self._wave, -n); self._wave[-n:] = block
        step = max(1, len(self._wave) // 4000)           # decimación visual
        self.curve.setData(self.t_axis[::step], self._wave[::step])
        self._elapsed_s = float(result["stats"].get("T", 0.0))
        self.lbl["L_inst"].setText(f"{result['L_inst']:.1f}")
        for k in ("Leq", "Lmax", "Lmin", "L10", "L50", "L90"):
            self.lbl[k].setText(f"{result['stats'][k]:.1f}")

    def update_spectrum(self, frames: list) -> None:
        """Recibe los cuadros de espectro completados con el último bloque de audio."""
        if not frames:
            return
        for fr in frames:
            self.spectrogram.push_frame(fr)
        if self.tabs.currentWidget() is self.spectrum:
            self.spectrum.update_frame(frames[-1])           # solo se dibuja lo visible
        elif self.tabs.currentWidget() is self.spectrogram:
            self.spectrogram.redraw()

    def on_analysis_configured(self, freqs: np.ndarray, hop_s: float, scale: str) -> None:
        self.spectrum.configure(freqs, scale)
        self.spectrogram.configure(freqs, hop_s)

    def set_calibration_status(self, text: str | None) -> None:
        if text:
            self.lbl_cal.setText(f"Calibrado: {text}")
            self.lbl_cal.setStyleSheet("color:#7bd88f;")
        else:
            self.lbl_cal.setText("Sin calibrar: niveles relativos a plena escala = 1 Pa, no dB SPL reales")
            self.lbl_cal.setStyleSheet("color:#ffb703;")

    def show_error(self, msg: str) -> None:
        self.statusBar().showMessage(f"Error: {msg}", 8000)
        self.btn.setChecked(False)
