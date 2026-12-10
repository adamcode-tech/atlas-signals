"""Simulated night of sleep: hypnogram (Markov chain) + wrist-style signals.

Synthetic by design. Stage effects follow textbook trends (HR lowest and most
regular in deep sleep, irregular in REM, movement in wake) with large
between-subject variation. It validates the pipeline, not the physiology.
Real-data target: a public wearable-sleep dataset such as DREAMT (PhysioNet),
which has wrist PPG + accelerometer with expert stage labels.
"""
import numpy as np

STAGES = ["wake", "light", "deep", "rem"]
EPOCH = 30  # seconds
# transition matrix per 30 s epoch (rows: from)
P = np.array([[0.92, 0.08, 0.00, 0.00],
              [0.02, 0.94, 0.02, 0.02],
              [0.00, 0.06, 0.94, 0.00],
              [0.03, 0.06, 0.00, 0.91]])


def hypnogram(rng, hours=7.5):
    n = int(hours * 3600 / EPOCH)
    s = np.zeros(n, int)
    s[0] = 0
    for i in range(1, n):
        p = P[s[i - 1]].copy()
        night = i / n
        if s[i - 1] == 1:                       # deep sleep early, REM late
            p[2] *= 3 * (1 - night) + 0.2
            p[3] *= 0.3 + 2.5 * night
        p /= p.sum()
        s[i] = rng.choice(4, p=p)
    return s


def epoch_ibi(rng, stage, hr0, hrv0, rsa_phase, effect):
    """Beat intervals for one 30 s epoch from stage-dependent parameters.

    `effect` (0..1) shrinks how strongly this person/night expresses the stage
    differences, as real wearables see wide inter-individual spread.
    """
    shrink = lambda v: 1 + (v - 1) * effect
    hr = hr0 * shrink([1.10, 1.0, 0.93, 1.03][stage]) * rng.normal(1, 0.025)
    sd = hrv0 * shrink([1.3, 1.0, 0.8, 1.4][stage]) * rng.lognormal(0, 0.25)
    rsa = 0.03 + (np.array([0.02, 0.035, 0.055, 0.02])[stage] - 0.03) * effect
    n = int(EPOCH * hr / 60) + 2
    mean = 60 / hr
    beats = np.cumsum(np.full(n, mean))
    ibi = mean * (1 + rsa * np.sin(2 * np.pi * 0.25 * beats + rsa_phase)) + rng.normal(0, sd * mean * 0.1, n)
    return ibi


def simulate_night(seed):
    rng = np.random.default_rng(seed)
    hr0, hrv0 = rng.uniform(52, 70), rng.uniform(0.25, 0.7)
    mot_scale = rng.uniform(0.6, 1.6)
    effect = rng.uniform(0.25, 0.9)
    hyp = hypnogram(rng)
    ibis, motion = [], []
    for st in hyp:
        ibi = epoch_ibi(rng, st, hr0, hrv0, rng.uniform(0, 6.28), effect)
        if rng.random() < 0.2:                        # sensor dropout / artefact
            ibi = ibi + rng.normal(0, 0.25, ibi.size)
        ibis.append(ibi)
        lam = [5, 1.5, 0.6, 0.9][st] * mot_scale   # movement counts per epoch
        motion.append(rng.poisson(lam))
    return hyp, ibis, np.array(motion)
