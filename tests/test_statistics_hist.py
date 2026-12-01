"""Auditoría #005 (H-011): percentiles por histograma de 0,1 dB frente al cálculo exacto, y
memoria constante en una medición de 8 h."""
import tracemalloc

import numpy as np
import pytest

from acoustic_meter.core import LevelStatistics
from acoustic_meter.core.detectors import P_REF
from acoustic_meter.core.statistics import HIST_BINS, HIST_STEP_DB


def feed(levels_db, fs=8.0, dt=0.125):
    """fs*dt = 1: cada muestra de fast_ms es un punto de la serie L(t)."""
    st = LevelStatistics(fs, dt)
    lv = np.asarray(levels_db, dtype=float)
    ms = P_REF ** 2 * 10 ** (lv / 10)
    st.update(np.sqrt(ms), ms)
    return st


@pytest.mark.parametrize("kind", ["normal", "uniform", "bimodal"])
@pytest.mark.parametrize("n", [1, 5, 10, 50, 90, 95, 99])
def test_histogram_percentiles_vs_exact_nearest_rank(kind, n):
    rng = np.random.default_rng(3)
    if kind == "normal":
        lv = rng.normal(65, 8, 50000)
    elif kind == "uniform":
        lv = rng.uniform(30, 100, 50000)
    else:
        lv = np.concatenate([rng.normal(45, 2, 30000), rng.normal(85, 3, 20000)])
    st = feed(lv)
    exacto = np.percentile(lv, 100 - n, method="inverted_cdf")
    assert abs(st.percentile(n) - exacto) <= 0.05 + 1e-9          # media clase
    assert abs(st.percentile(n) - np.percentile(lv, 100 - n)) <= HIST_STEP_DB   # vs lineal (<= 0,1 dB)


def test_histogram_extremes_and_empty():
    st = LevelStatistics(8.0)
    assert np.isnan(st.percentile(50))
    st = feed([50.0, 60.0, 70.0])
    assert st.percentile(100) == pytest.approx(50.0, abs=0.05 + 1e-9)    # L100 = mínimo
    assert st.percentile(0) == pytest.approx(70.0, abs=0.05 + 1e-9)      # L0 = máximo
    with pytest.raises(ValueError):
        st.percentile(101)


def test_histogram_out_of_range_is_counted_not_lost():
    st = feed([-60.0, 200.0, 60.0])
    assert st.n_clipped == 2 and st.n_samples == 3


def test_histogram_reset_and_summary_unchanged_api():
    st = feed(np.full(100, 70.0))
    s = st.summary()
    assert s["L10"] == s["L50"] == s["L90"] == pytest.approx(70.0, abs=0.05 + 1e-9)
    assert s["Lmax"] == pytest.approx(70.0) and s["Lmin"] == pytest.approx(70.0)
    st.reset()
    assert st.n_samples == 0 and np.isnan(st.percentile(50))


def test_memory_is_constant_over_8_hours():
    """8 h a dt = 0,125 s son 230 400 niveles. La lista anterior los guardaba todos (~8 MB);
    el histograma ocupa 1800 contadores fijos. Se mide con tracemalloc entre 1 h y 8 h."""
    fs, dt = 800.0, 0.125                                    # n_step = 100 muestras por nivel
    st = LevelStatistics(fs, dt)
    rng = np.random.default_rng(5)

    def feed_hours(h):
        for _ in range(int(h * 3600)):                       # bloques de 1 s
            ms = P_REF ** 2 * 10 ** (rng.normal(65, 5, 800) / 10)
            st.update(np.sqrt(ms), ms)

    feed_hours(1)
    tracemalloc.start()
    base = tracemalloc.get_traced_memory()[0]
    feed_hours(7)
    growth = tracemalloc.get_traced_memory()[0] - base
    tracemalloc.stop()
    assert st.n_samples == 8 * 3600 * 8                      # 230 400 niveles
    assert st._hist.nbytes == HIST_BINS * 8 == 14400
    assert growth < 50_000                                   # sin crecimiento apreciable (< 50 KB)
    assert abs(st.percentile(50) - 65.0) < 0.2               # y el resultado sigue siendo correcto
