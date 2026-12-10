# 03 · Vocal arousal from timbre and prosody

A small source-filter synthesiser (`synth_voice.py`) produces 2 s vowel-like utterances with per-speaker baselines (pitch, jitter, spectral tilt, rate) and a per-speaker "expressivity", so some people barely change when aroused. Features (`features.py`): F0 mean / variability / jitter (pYIN), spectral tilt proxy, centroid, energy variability, 8 MFCCs. **Leave-one-speaker-out.**

| features | model | F1 | AUC |
|---|---|---|---|
| raw | logreg | 0.74 | 0.82 |
| normalised to speaker's calm calibration clips | logreg | 0.81 | 0.88 |

A deep voice is not a calm voice: without per-speaker normalisation, identity dominates (left plot).
Caveat: synthetic audio; real emotional speech is far messier. Intended real-data test: a public acted-emotion corpus (e.g. CREMA-D, RAVDESS), followed by consented, in-the-wild recordings, since acted speech overstates real performance.

Privacy note: for an always-on earable, I would compute these features on-device and discard audio.
