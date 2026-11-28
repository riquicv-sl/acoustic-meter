"""Núcleo DSP: independiente de GUI y de hardware (solo numpy/scipy)."""
from .weighting import FrequencyWeighting, weighting_response_db
from .octave import OctaveFilterBank, band_center_frequencies, band_edges
from .detectors import TimeWeighting, Calibration, level_db, P_REF
from .statistics import LevelStatistics, leq_from_levels
from .meter import SoundLevelMeter
from .resampler import StreamingUpsampler, internal_rate
from .windows import get_window, WindowSpec
from .spectrum import SpectrumAnalyzer
from .averaging import SpectralAverager, PeakHold, PEAK_RATES
from .fftbands import fractional_octave_from_fft
from .calibration import (CalibrationResult, MicCompensation, measure_calibrator,
                          overload_detected, save_calibration, load_calibration)

__all__ = [
    "FrequencyWeighting", "weighting_response_db",
    "OctaveFilterBank", "band_center_frequencies", "band_edges",
    "TimeWeighting", "Calibration", "level_db", "P_REF",
    "LevelStatistics", "leq_from_levels", "SoundLevelMeter",
]
