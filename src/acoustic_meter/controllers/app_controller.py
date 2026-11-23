"""Controlador (MVC): conecta Vista <-> Modelo (SoundLevelMeter) <-> hilo de audio."""
from __future__ import annotations

from acoustic_meter.audio.capture import AudioWorker
from acoustic_meter.core import Calibration, SoundLevelMeter


class AppController:
    def __init__(self, view, fs: int = 48000):
        self.view, self.fs = view, fs
        self.weighting, self.time_w = "A", "F"
        self.worker: AudioWorker | None = None
        view.start_requested.connect(self.start)
        view.stop_requested.connect(self.stop)
        view.weighting_changed.connect(lambda w: self._set(weighting=w))
        view.time_weighting_changed.connect(lambda t: self._set(time_w=t))

    def _set(self, weighting=None, time_w=None):
        self.weighting = weighting or self.weighting
        self.time_w = time_w or self.time_w
        if self.worker and self.worker.isRunning():     # aplica en caliente
            self.stop(); self.start(self.view.cmb_dev.currentData())

    def start(self, device):
        # Calibración provisional: FS=1 <-> 1 Pa. Se reemplaza en la Fase 2 (diálogo de calibración).
        meter = SoundLevelMeter(self.fs, self.weighting, self.time_w, Calibration(1.0))
        self.worker = AudioWorker(meter, device, self.fs)
        self.worker.block_ready.connect(self.view.update_view)
        self.worker.error.connect(self.view.show_error)
        self.worker.start()

    def stop(self):
        if self.worker:
            self.worker.stop(); self.worker = None
