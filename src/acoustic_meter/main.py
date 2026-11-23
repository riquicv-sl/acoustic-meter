"""Punto de entrada: python -m acoustic_meter.main"""
import sys

from PySide6.QtWidgets import QApplication

from acoustic_meter.audio.capture import list_input_devices
from acoustic_meter.controllers.app_controller import AppController
from acoustic_meter.ui.main_window import MainWindow


def main() -> int:
    app = QApplication(sys.argv)
    win = MainWindow(list_input_devices())
    controller = AppController(win)   # noqa: F841 (mantiene vivas las conexiones)
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
