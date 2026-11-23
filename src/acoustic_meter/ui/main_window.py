"""Ventana principal (Vista, MVC): forma de onda + lecturas del sonómetro."""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QComboBox, QDockWidget, QGridLayout, QLabel,
                               QMainWindow, QPushButton, QToolBar, QWidget)

DARK_QSS = """
QMainWindow, QDockWidget, QWidget { background:#14181f; color:#d8dee9;
    font-family:'Segoe UI','Inter',sans-serif; font-size:13px; }
QPushButton { background:#2b3442; border:1px solid #3b475a; padding:6px 14px; border-radius:4px; }
QPushButton:hover { background:#36425a; }
QLabel#big { font-size:34px; font-weight:600; color:#4cc9f0; }
"""


class MainWindow(QMainWindow):
    """La vista solo emite señales y muestra datos; no contiene lógica DSP."""

    start_requested = Signal(object)   # device id
    stop_requested = Signal()
    weighting_changed = Signal(str)
    time_weighting_changed = Signal(str)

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
        for w in (self.cmb_dev, self.cmb_w, self.cmb_t, self.btn):
            tb.addWidget(w)
        self.btn.toggled.connect(self._on_toggle)
        self.cmb_w.currentTextChanged.connect(self.weighting_changed)
        self.cmb_t.currentTextChanged.connect(self.time_weighting_changed)

        # --- forma de onda (pyqtgraph) ---
        self.plot = pg.PlotWidget(background="#0e1117")
        self.plot.setYRange(-1, 1); self.plot.showGrid(x=True, y=True, alpha=0.2)
        self.plot.setLabel("left", "Amplitud (FS)"); self.plot.setLabel("bottom", "Tiempo (s)")
        self.curve = self.plot.plot(pen=pg.mkPen("#4cc9f0", width=1))
        self.t_axis = np.linspace(-self.WAVE_SECONDS, 0, len(self._wave))
        self.setCentralWidget(self.plot)

        # --- panel de lecturas (dock acoplable) ---
        panel = QWidget(); grid = QGridLayout(panel)
        self.lbl = {}
        for r, key in enumerate(("L_inst", "Leq", "Lmax", "Lmin", "L10", "L50", "L90")):
            name = QLabel(key); val = QLabel("--.-"); val.setObjectName("big" if r == 0 else "")
            grid.addWidget(name, r, 0); grid.addWidget(val, r, 1); self.lbl[key] = val
        dock = QDockWidget("Lecturas (dB)", self); dock.setWidget(panel)
        self.addDockWidget(Qt.RightDockWidgetArea, dock)

    def _on_toggle(self, on: bool):
        self.btn.setText("■ Detener" if on else "▶ Iniciar")
        (self.start_requested.emit(self.cmb_dev.currentData()) if on
         else self.stop_requested.emit())

    # --- slots llamados por el controlador ---
    def update_view(self, block: np.ndarray, result: dict) -> None:
        n = len(block)
        self._wave = np.roll(self._wave, -n); self._wave[-n:] = block
        step = max(1, len(self._wave) // 4000)           # decimación visual
        self.curve.setData(self.t_axis[::step], self._wave[::step])
        self.lbl["L_inst"].setText(f"{result['L_inst']:.1f}")
        for k in ("Leq", "Lmax", "Lmin", "L10", "L50", "L90"):
            self.lbl[k].setText(f"{result['stats'][k]:.1f}")

    def show_error(self, msg: str) -> None:
        self.statusBar().showMessage(f"Error: {msg}", 8000)
        self.btn.setChecked(False)
