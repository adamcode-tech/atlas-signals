# 01 · Stress from heart-rate variability

Pipeline: PPG at 64 Hz → peak detection (NeuroKit2) → 120 s windows, 60 s step → HRV features (`common/hrv.py`: mean HR, SDNN, RMSSD, pNN50, log HF power, LF/HF) → logistic regression / random forest.

Evaluation is **leave-one-subject-out**; window-level random splits leak identity and inflate scores.
"Personal" divides each feature by the mean of a separate 4-minute resting calibration recording, excluded from scoring.

| setting | model | F1 | AUC |
|---|---|---|---|
| raw | logreg | 0.77 | 0.85 |
| personal | logreg | 0.92 | 0.97 |
| personal | random forest | 0.95 | 0.98 |

Caveats: synthetic data; LF/HF is unreliable on 2-minute windows (literature suggests longer); with real data expect lower scores, and motion artefacts will matter far more than here.

`python train.py` · real data: `python wesad_loader.py /path/to/WESAD` exports feature windows to CSV (training on them is not wired up yet).
