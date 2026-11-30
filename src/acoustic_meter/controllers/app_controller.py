"""Controlador (MVC): conecta Vista <-> Modelo (SoundLevelMeter, SpectrumPipeline) <-> hilos de audio."""
from __future__ import annotations

from pathlib import Path

from acoustic_meter.audio.capture import AudioWorker, CalibrationRecorder
from acoustic_meter.controllers.spectrum_pipeline import AnalysisSettings, SpectrumPipeline
from acoustic_meter.core import (Calibration, SoundLevelMeter, load_calibration,
                                 measure_calibrator, save_calibration)

CAL_FILE = Path.home() / ".acoustic_meter" / "calibration.json"


class AppController:
    def __init__(self, view, fs: int = 48000, cal_file: Path = CAL_FILE):
        self.view, self.fs, self.cal_file = view, fs, Path(cal_file)
        self.weighting, self.time_w = "A", "F"
        self.calibration = Calibration(1.0)
        self.worker: AudioWorker | None = None
        self.recorder: CalibrationRecorder | None = None
        self.pipeline = SpectrumPipeline(fs, self.calibration, AnalysisSettings())

        view.start_requested.connect(self.start)
        view.stop_requested.connect(self.stop)
        view.weighting_changed.connect(lambda w: self._set(weighting=w))
        view.time_weighting_changed.connect(lambda t: self._set(time_w=t))
        view.analysis_changed.connect(self.change_analysis)
        view.reset_requested.connect(self.pipeline.reset)
        view.calibrate_requested.connect(self.open_calibration)

        self._load_saved_calibration()
        self._announce_analysis()

    # ------------------------------------------------------------------ sonómetro / audio
    def _set(self, weighting=None, time_w=None):
        self.weighting = weighting or self.weighting
        self.time_w = time_w or self.time_w
        if self.worker and self.worker.isRunning():     # aplica en caliente
            self.stop(); self.start(self.view.cmb_dev.currentData())

    def start(self, device):
        meter = SoundLevelMeter(self.fs, self.weighting, self.time_w, self.calibration)
        self.pipeline.set_calibration(self.calibration)
        self.pipeline.reset()
        self.worker = AudioWorker(meter, device, self.fs)
        self.worker.block_ready.connect(self._on_block)
        self.worker.error.connect(self.view.show_error)
        self.worker.start()

    def stop(self):
        if self.worker:
            self.worker.stop(); self.worker = None

    def _on_block(self, block, result):
        self.view.update_view(block, result)
        self.view.update_spectrum(self.pipeline.push(block))

    # ------------------------------------------------------------------ espectro
    def change_analysis(self, changes: dict) -> None:
        self.pipeline.configure(**changes)
        self._announce_analysis()

    def _announce_analysis(self) -> None:
        self.view.on_analysis_configured(self.pipeline.analyzer.freqs, self.pipeline.hop_s,
                                         self.pipeline.settings.scale)

    # ------------------------------------------------------------------ calibración
    def open_calibration(self) -> None:
        from acoustic_meter.ui.calibration_dialog import CalibrationDialog
        self.view.btn.setChecked(False)                  # libera el dispositivo (emite stop)
        dlg = CalibrationDialog(self.view)
        dlg.measure_requested.connect(lambda lvl, f, c: self._measure(dlg, lvl, f, c))
        dlg.cancel_requested.connect(self._cancel_recording)
        if dlg.exec() and dlg.result is not None and dlg.result.accepted:
            self.apply_calibration(dlg.result)

    def _measure(self, dlg, level_db: float, freq: float, corr: float) -> None:
        self.recorder = CalibrationRecorder(self.view.cmb_dev.currentData(), self.fs, 5.0)
        self.recorder.progress.connect(dlg.set_progress)
        self.recorder.error.connect(dlg.show_error)
        self.recorder.finished_ok.connect(
            lambda x: dlg.show_result(measure_calibrator(
                x, self.fs, cal_level_db=level_db, cal_freq=freq, pressure_correction_db=corr)))
        self.recorder.start()

    def _cancel_recording(self) -> None:
        if self.recorder:
            self.recorder.cancel(); self.recorder.wait(2000); self.recorder = None

    def apply_calibration(self, result) -> None:
        self.calibration = result.to_calibration()
        self.pipeline.set_calibration(self.calibration)
        try:
            self.cal_file.parent.mkdir(parents=True, exist_ok=True)
            save_calibration(self.cal_file, result, device=self.view.cmb_dev.currentText())
        except OSError as exc:
            self.view.show_error(f"no se pudo guardar la calibración: {exc}")
        self.view.set_calibration_status(f"{result.level_db:g} dB @ {result.freq_hz:g} Hz")

    def _load_saved_calibration(self) -> None:
        """Recupera la última calibración. Aviso: vale solo si no cambió la ganancia de entrada."""
        if not self.cal_file.exists():
            return
        try:
            r = load_calibration(self.cal_file)
        except ValueError:
            return
        self.calibration = r.to_calibration()
        self.pipeline.set_calibration(self.calibration)
        self.view.set_calibration_status(f"{r.level_db:g} dB @ {r.freq_hz:g} Hz (guardada; recalibre si cambió la ganancia)")
