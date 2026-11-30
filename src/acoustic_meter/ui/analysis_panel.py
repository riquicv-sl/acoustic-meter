"""Panel de ajustes del análisis espectral (Vista, MVC): solo emite señales."""
from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QComboBox, QFormLayout, QPushButton, QWidget

from acoustic_meter.controllers.spectrum_pipeline import AVERAGING_PRESETS, FFT_SIZES, WINDOWS

PEAK_OPTIONS = {"Desactivada": None, "Rápida (32 dB/s)": "fast", "Media (20 dB/s)": "medium",
                "Lenta (4 dB/s)": "slow", "Permanente": "forever"}
SCALE_OPTIONS = {"RMS (dB SPL)": "rms", "Amplitud pico": "amplitude",
                 "PSD (Pa²/Hz)": "psd", "ASD (Pa/√Hz)": "asd"}


class AnalysisPanel(QWidget):
    analysis_changed = Signal(dict)          # claves = campos de AnalysisSettings que cambian
    reset_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.cmb_fft = QComboBox(); self.cmb_win = QComboBox(); self.cmb_avg = QComboBox()
        self.cmb_peak = QComboBox(); self.cmb_scale = QComboBox(); self.cmb_w = QComboBox()
        for n in FFT_SIZES:
            self.cmb_fft.addItem(f"{n}", n)
        self.cmb_fft.setCurrentIndex(FFT_SIZES.index(8192))
        for w in WINDOWS:
            self.cmb_win.addItem(w, w)
        self.cmb_avg.addItems(list(AVERAGING_PRESETS))
        for k, v in PEAK_OPTIONS.items():
            self.cmb_peak.addItem(k, v)
        for k, v in SCALE_OPTIONS.items():
            self.cmb_scale.addItem(k, v)
        self.cmb_w.addItems(["Z", "A", "C"])
        self.btn_reset = QPushButton("Reiniciar promedio y picos")

        form = QFormLayout(self)
        form.addRow("Tamaño FFT", self.cmb_fft)
        form.addRow("Ventana", self.cmb_win)
        form.addRow("Promediado", self.cmb_avg)
        form.addRow("Retención de picos", self.cmb_peak)
        form.addRow("Escala", self.cmb_scale)
        form.addRow("Ponderación", self.cmb_w)
        form.addRow(self.btn_reset)

        self.cmb_fft.currentIndexChanged.connect(lambda _: self.analysis_changed.emit({"n_fft": self.cmb_fft.currentData()}))
        self.cmb_win.currentIndexChanged.connect(lambda _: self.analysis_changed.emit({"window": self.cmb_win.currentData()}))
        self.cmb_avg.currentTextChanged.connect(lambda t: self.analysis_changed.emit({"averaging": t}))
        self.cmb_peak.currentIndexChanged.connect(lambda _: self.analysis_changed.emit({"peak_hold": self.cmb_peak.currentData()}))
        self.cmb_scale.currentIndexChanged.connect(lambda _: self.analysis_changed.emit({"scale": self.cmb_scale.currentData()}))
        self.cmb_w.currentTextChanged.connect(lambda t: self.analysis_changed.emit({"weighting": t}))
        self.btn_reset.clicked.connect(self.reset_requested)
