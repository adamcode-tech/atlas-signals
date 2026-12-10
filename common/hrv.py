"""Heart-rate-variability features from beat-to-beat intervals (IBI, seconds).

Used by the stress and sleep projects so both share one tested implementation.
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import interp1d
from scipy.signal import detrend, medfilt, welch


def clean_ibi(ibi, lo: float = 0.3, hi: float = 2.0, tol: float = 0.25) -> np.ndarray:
    """Drop physiologically impossible intervals and outliers vs. a running median."""
    ibi = np.asarray(ibi, dtype=float)
    ibi = ibi[(ibi > lo) & (ibi < hi)]
    if ibi.size < 5:
        return ibi
    med = medfilt(ibi, 5)
    return ibi[np.abs(ibi - med) < tol * med]


def band_power(ibi: np.ndarray, lo: float, hi: float, fs: float = 4.0) -> float:
    t = np.cumsum(ibi)
    t = t - t[0]
    if t[-1] < 30:  # too short for a meaningful spectrum
        return float("nan")
    grid = np.arange(0, t[-1], 1 / fs)
    x = detrend(interp1d(t, ibi, kind="cubic", fill_value="extrapolate")(grid))
    f, p = welch(x, fs=fs, nperseg=min(256, len(x)))
    m = (f >= lo) & (f < hi)
    return float(np.trapezoid(p[m], f[m])) if m.any() else float("nan")


def hrv_features(ibi) -> dict:
    """Time- and frequency-domain HRV. Returns NaNs if too few beats."""
    ibi = clean_ibi(ibi)
    keys = ["mean_hr", "sdnn", "rmssd", "pnn50", "log_hf", "lf_hf"]
    if ibi.size < 10:
        return {k: float("nan") for k in keys}
    d = np.diff(ibi) * 1000
    lf, hf = band_power(ibi, 0.04, 0.15), band_power(ibi, 0.15, 0.40)
    return {
        "mean_hr": 60.0 / ibi.mean(),
        "sdnn": float(np.std(ibi, ddof=1) * 1000),
        "rmssd": float(np.sqrt(np.mean(d**2))),
        "pnn50": float(np.mean(np.abs(d) > 50) * 100),
        "log_hf": float(np.log(hf + 1e-9)),
        "lf_hf": float(lf / (hf + 1e-9)),
    }
