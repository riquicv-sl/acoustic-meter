"""Diálogo de calibración (Vista, MVC). No graba ni calcula: emite una solicitud y muestra el
resultado que devuelve el controlador (docs/FASE2_arquitectura.md §6)."""
from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout, QLabel,
                               QProgressBar, QPushButton, QVBoxLayout)

from acoustic_meter.core import CalibrationResult


class CalibrationDialog(QDialog):
    measure_requested = Signal(float, float, float)     # nivel (dB), frecuencia (Hz), corrección (dB)
    cancel_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Calibración con calibrador acústico")
        self.setMinimumWidth(460)
        self.result: CalibrationResult | None = None

        self.spn_level = QDoubleSpinBox(); self.spn_level.setRange(50, 140)
        self.spn_level.setDecimals(2); self.spn_level.setValue(94.0); self.spn_level.setSuffix(" dB SPL")
        self.spn_freq = QDoubleSpinBox(); self.spn_freq.setRange(50, 8000)
        self.spn_freq.setDecimals(1); self.spn_freq.setValue(1000.0); self.spn_freq.setSuffix(" Hz")
        self.spn_corr = QDoubleSpinBox(); self.spn_corr.setRange(-5, 5)
        self.spn_corr.setDecimals(2); self.spn_corr.setSingleStep(0.05); self.spn_corr.setSuffix(" dB")
        self.spn_corr.setToolTip("Corrección por presión estática/altitud según el certificado "
                                 "del calibrador (a la altitud de Quito no es despreciable).")
        form = QFormLayout()
        form.addRow("Nivel del calibrador", self.spn_level)
        form.addRow("Frecuencia", self.spn_freq)
        form.addRow("Corrección de presión", self.spn_corr)

        self.lbl_info = QLabel(
            "1. Acople el calibrador al micrófono y enciéndalo.\n"
            "2. No cambie la ganancia de entrada de la tarjeta después de calibrar: el sistema "
            "operativo no permite leerla y la calibración dejaría de ser válida.\n"
            "3. Pulse «Medir» (5 s).")
        self.lbl_info.setWordWrap(True)
        self.btn_measure = QPushButton("Medir")
        self.progress = QProgressBar(); self.progress.setRange(0, 100)
        self.lbl_result = QLabel(""); self.lbl_result.setWordWrap(True)
        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttons.button(QDialogButtonBox.Ok).setText("Aplicar calibración")
        self.buttons.button(QDialogButtonBox.Ok).setEnabled(False)

        lay = QVBoxLayout(self)
        for w in (self.lbl_info,):
            lay.addWidget(w)
        lay.addLayout(form)
        lay.addWidget(self.btn_measure); lay.addWidget(self.progress)
        lay.addWidget(self.lbl_result); lay.addWidget(self.buttons)

        self.btn_measure.clicked.connect(self._on_measure)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self._on_cancel)

    def _on_measure(self) -> None:
        self.result = None
        self.buttons.button(QDialogButtonBox.Ok).setEnabled(False)
        self.btn_measure.setEnabled(False)
        self.progress.setValue(0)
        self.lbl_result.setText("Midiendo…")
        self.lbl_result.setStyleSheet("")
        self.measure_requested.emit(self.spn_level.value(), self.spn_freq.value(),
                                    self.spn_corr.value())

    def _on_cancel(self) -> None:
        self.cancel_requested.emit()
        self.reject()

    # --- slots del controlador ---
    def set_progress(self, fraction: float) -> None:
        self.progress.setValue(int(round(100 * fraction)))

    def show_result(self, result: CalibrationResult) -> None:
        self.result = result
        self.btn_measure.setEnabled(True)
        self.progress.setValue(100)
        if result.accepted:
            self.lbl_result.setStyleSheet("color:#7bd88f;")
            self.lbl_result.setText(
                f"ACEPTADA — sensibilidad de entrada: {result.pa_per_fs:.4g} Pa por plena escala "
                f"({result.spl_offset_db:.2f} dB).\n"
                f"Estabilidad {result.stability_db:.3f} dB (máx. 0,05) · SNR {result.snr_db:.1f} dB.")
            self.buttons.button(QDialogButtonBox.Ok).setEnabled(True)
        else:
            self.lbl_result.setStyleSheet("color:#ff6b6b;")
            self.lbl_result.setText(f"RECHAZADA — {result.reason}")

    def show_error(self, msg: str) -> None:
        self.btn_measure.setEnabled(True)
        self.lbl_result.setStyleSheet("color:#ff6b6b;")
        self.lbl_result.setText(f"Error: {msg}")
