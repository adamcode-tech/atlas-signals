"""Tiny source-filter voice synthesiser for development (no audio dataset needed).

Vowel-like speech: a glottal pulse train with F0 contour, jitter and shimmer,
passed through formant resonators, plus breath noise and syllable-rate
amplitude modulation. "Aroused" speech has higher and more variable F0, more
jitter, flatter spectral tilt (stronger high frequencies) and faster rate.
These mappings follow commonly reported trends in the voice-emotion literature
but the effect sizes here are chosen by me; this is synthetic data.
"""
import numpy as np
from scipy.signal import lfilter

SR = 16000
FORMANTS = {"a": (750, 1150, 2600), "e": (500, 1800, 2500), "o": (500, 900, 2400)}


def _resonator(x, f, bw=90):
    r = np.exp(-np.pi * bw / SR)
    th = 2 * np.pi * f / SR
    return lfilter([1 - r], [1, -2 * r * np.cos(th), r * r], x)


def speaker_traits(rng):
    """Per-speaker baseline and how strongly this speaker expresses arousal."""
    return {"f0": rng.choice([rng.uniform(95, 140), rng.uniform(170, 230)]),
            "jit0": rng.uniform(0.004, 0.014), "a0": rng.uniform(0.90, 0.97),
            "sd0": rng.uniform(0.03, 0.09), "rate0": rng.uniform(3.5, 5),
            "expr": rng.uniform(0.15, 1.0)}


def synth(rng, spk, aroused, dur=2.0):
    n = int(dur * SR)
    t = np.arange(n) / SR
    e = spk["expr"] * (1 if aroused else 0)
    e = e * rng.uniform(0.4, 1.2) if aroused else 0.0   # utterance-level variation
    f0m = spk["f0"] * (1 + 0.15 * e) * rng.normal(1, 0.05)
    f0_sd = spk["sd0"] * (1 + 0.9 * e) * rng.lognormal(0, 0.2)
    contour = f0m * (1 + f0_sd * np.sin(2 * np.pi * rng.uniform(0.5, 1.5) * t + rng.uniform(0, 6)))
    jit = spk["jit0"] * (1 + 1.0 * e) * rng.lognormal(0, 0.25)
    pulses, i = np.zeros(n), 0
    while i < n:
        period = SR / (contour[i] * (1 + rng.normal(0, jit)))
        pulses[i] = 1 + rng.normal(0, 0.05)       # shimmer
        i += max(int(period), 20)
    a = np.clip(spk["a0"] - 0.07 * e + rng.normal(0, 0.01), 0.8, 0.985)  # spectral tilt
    src = lfilter([1], [1, -a], pulses) + rng.normal(0, 0.002, n)
    vowel = FORMANTS[rng.choice(list(FORMANTS))]
    y = sum(_resonator(src, f * rng.normal(1, 0.03)) * g for f, g in zip(vowel, (1, 0.6, 0.3)))
    rate = spk["rate0"] * (1 + 0.25 * e)
    env = 0.55 + 0.45 * np.sin(2 * np.pi * rate * t) ** 2
    y = y * env + rng.normal(0, 0.003, n)
    return (y / (np.abs(y).max() + 1e-9) * 0.5).astype(np.float32)
