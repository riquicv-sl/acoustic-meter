"""Lanzador: ejecute este archivo (por ejemplo desde Thonny o con `python run.py`).

Requiere:  pip install PySide6 pyqtgraph sounddevice numpy scipy
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from acoustic_meter.main import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
