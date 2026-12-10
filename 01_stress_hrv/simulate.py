"""Simulated wrist-PPG sessions (rest vs. stress) for pipeline development.

IMPORTANT: this is synthetic. Stress is encoded as higher heart rate and lower
beat-to-beat randomness, with strong between-subject variation and motion
artefacts so the task is not trivially separable. Results on this data validate
the *pipeline and evaluation protocol*, not the physiology. Use
`wesad_loader.py` for real data.
"""
from __future__ import annotations

import numpy as np
import neurokit2 as nk

FS = 64  # Hz, same as the Empatica E4 BVP stream in WESAD


def ppg_to_ibi(sig: np.ndarray) -> np.ndarray:
    peaks = np.asarray(nk.ppg_findpeaks(sig, sampling_rate=FS)["PPG_Peaks"]) / FS
    return np.diff(peaks)


def simulate_subject(seed: int, minutes_per_state: int = 6, calib_minutes: int = 4):
    """Return {state: ppg_signal} for one synthetic subject.

    "calibration" is a separate resting recording, used only to personalise.
    """
    rng = np.random.default_rng(seed)
    base_hr = rng.uniform(55, 82)
    base_var = rng.uniform(0.03, 0.09)           # subject's resting variability
    d_hr = rng.normal(9, 6)                      # stress response differs a lot
    var_drop = np.clip(rng.normal(0.65, 0.2), 0.3, 1.1)
    out = {}
    for state, hr, var in [("rest", base_hr, base_var),
                           ("stress", base_hr + d_hr, base_var * var_drop)]:
        sig = nk.ppg_simulate(
            duration=minutes_per_state * 60, sampling_rate=FS, heart_rate=float(hr),
            ibi_randomness=float(var), frequency_modulation=0.2,
            motion_amplitude=float(rng.uniform(0.1, 0.5)),
            burst_number=int(rng.integers(0, 6)), burst_amplitude=0.6,
            random_state=int(rng.integers(1e9)),
        )
        out[state] = sig
    out["calibration"] = nk.ppg_simulate(
        duration=calib_minutes * 60, sampling_rate=FS, heart_rate=float(base_hr),
        ibi_randomness=float(base_var), frequency_modulation=0.2,
        motion_amplitude=float(rng.uniform(0.1, 0.5)), burst_number=0,
        random_state=int(rng.integers(1e9)),
    )
    return out
