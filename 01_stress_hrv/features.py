import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from common.hrv import hrv_features

FS = 64


def window_features(peak_times: np.ndarray, win_s: int = 120, step_s: int = 60):
    """Slide a window over beat times, return one HRV feature row per window."""
    rows, t0, end = [], peak_times.min(), peak_times.max()
    while t0 + win_s <= end:
        m = (peak_times >= t0) & (peak_times < t0 + win_s)
        rows.append(hrv_features(np.diff(peak_times[m])))
        t0 += step_s
    return rows
