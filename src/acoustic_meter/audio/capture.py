"""Adquisición de audio sin bloquear la UI.

Flujo:  tarjeta de sonido -> callback PortAudio (hilo de tiempo real)
        -> queue.Queue (acotada) -> AudioWorker (QThread) -> señales Qt -> UI

El callback NO hace DSP ni toca Qt: solo copia el bloque y lo encola. Si la cola
se llena (consumidor lento) se descarta el bloque y se cuenta (`dropped`).
"""
from __future__ import annotations

import queue

import numpy as np
from PySide6.QtCore import QThread, Signal

try:  # sounddevice es opcional para poder importar el módulo en CI sin audio
    import sounddevice as sd
except Exception:  # pragma: no cover
    sd = None


def list_input_devices() -> list[tuple[int, str]]:
    if sd is None:
        return []
    return [(i, d["name"]) for i, d in enumerate(sd.query_devices())
            if d["max_input_channels"] > 0]


class AudioWorker(QThread):
    """Hilo que consume bloques de audio y emite resultados del sonómetro."""

    block_ready = Signal(object, dict)   # (bloque float32, resultado del medidor)
    error = Signal(str)

    def __init__(self, meter, device: int | None = None, fs: int = 48000,
                 blocksize: int = 2400, parent=None):
        super().__init__(parent)
        self.meter, self.device, self.fs, self.blocksize = meter, device, fs, blocksize
        self._q: queue.Queue = queue.Queue(maxsize=64)
        self._running = False
        self.dropped = 0

    def _callback(self, indata, frames, time_info, status):
        if status:
            self.dropped += 1
        try:
            self._q.put_nowait(indata[:, 0].copy())
        except queue.Full:
            self.dropped += 1

    def run(self) -> None:
        if sd is None:
            self.error.emit("sounddevice no está instalado")
            return
        self._running = True
        try:
            with sd.InputStream(device=self.device, channels=1, samplerate=self.fs,
                                blocksize=self.blocksize, dtype="float32",
                                callback=self._callback):
                while self._running:
                    try:
                        block = self._q.get(timeout=0.2)
                    except queue.Empty:
                        continue
                    self.block_ready.emit(block, self.meter.process(block))
        except Exception as exc:  # dispositivo ocupado, sin permisos, etc.
            self.error.emit(str(exc))

    def stop(self) -> None:
        self._running = False
        self.wait(2000)


class CalibrationRecorder(QThread):
    """Graba `seconds` s del dispositivo (fracción de plena escala) para calibrar.

    Emite progress(0..1) y, al terminar, finished_ok(muestras float32) o error(mensaje).
    Se puede cancelar con cancel().
    """

    progress = Signal(float)
    finished_ok = Signal(object)
    error = Signal(str)

    def __init__(self, device: int | None, fs: int, seconds: float = 5.0, parent=None):
        super().__init__(parent)
        self.device, self.fs, self.seconds = device, fs, float(seconds)
        self._chunks: list[np.ndarray] = []
        self._cancel = False

    def _callback(self, indata, frames, time_info, status):
        self._chunks.append(indata[:, 0].copy())

    def cancel(self) -> None:
        self._cancel = True

    def run(self) -> None:
        if sd is None:
            self.error.emit("sounddevice no está instalado")
            return
        target = int(self.seconds * self.fs)
        got = 0
        try:
            with sd.InputStream(device=self.device, channels=1, samplerate=self.fs,
                                dtype="float32", callback=self._callback):
                while got < target and not self._cancel:
                    self.msleep(50)
                    got = sum(len(c) for c in self._chunks)
                    self.progress.emit(min(1.0, got / target))
        except Exception as exc:
            self.error.emit(str(exc))
            return
        if self._cancel:
            return
        self.finished_ok.emit(np.concatenate(self._chunks)[:target])
