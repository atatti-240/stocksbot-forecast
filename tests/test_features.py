"""Feature-engineering unit tests, focused on the z-score degeneracy fix:
a constant window (e.g. a dry spell, precip_sum all-zero) must yield a z-score
of 0, not NaN — otherwise dropna() discards every dry-spell row and the
inference feature row freezes days in the past."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.engineer import BASE_COLS, engineer_features


def _frame(precip, n=40):
    """A daily frame with varying temps/humidity but a caller-supplied precip."""
    dates = pd.date_range("2026-01-01", periods=n, freq="D")
    data = {c: np.linspace(50.0, 60.0, n) + (i * 0.3)
            for i, c in enumerate(BASE_COLS)}
    data["precip_sum"] = np.asarray(precip, dtype=float)
    data["date"] = dates
    return pd.DataFrame(data)


def test_zscore_zero_std_yields_zero_not_nan():
    out = engineer_features(_frame([0.0] * 40))   # 40-day dry spell
    last = out.iloc[-1]
    for w in (3, 7, 14, 30):
        assert last[f"precip_sum_z{w}"] == 0.0, f"precip_sum_z{w} should be 0"
    # Non-constant series keep a real, generally non-zero z-score.
    assert np.isfinite(last["temp_max_z7"])


def test_zscore_early_rows_stay_nan():
    # Insufficient history must remain NaN so training still drops those rows.
    out = engineer_features(_frame([0.0] * 40))
    assert pd.isna(out.iloc[0]["precip_sum_z30"])
    assert pd.isna(out.iloc[0]["temp_max_z7"])


def test_zscore_normal_variation_unchanged():
    # A genuinely varying precip series produces finite, non-trivial z-scores.
    rng = np.cumsum(np.abs(np.sin(np.arange(40))))  # strictly varying, std>0
    out = engineer_features(_frame(rng))
    last = out.iloc[-1]
    assert np.isfinite(last["precip_sum_z7"])
