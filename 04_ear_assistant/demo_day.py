"""Run the full chain on one simulated morning and write state.json.

PPG (simulated) -> beat detection -> HRV windows -> personalised stress model
(project 01) -> coach (this folder) -> spoken nudges. Sleep (project 02) and
voice arousal (project 03) are computed the same way and exposed through the
MCP server. Everything here is synthetic; see the top-level README.
"""
import sys, json, pathlib
from datetime import datetime, timedelta
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd, neurokit2 as nk
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingClassifier

import importlib.util


def load_project(folder: str):
    """Import <folder>/train.py in isolation (the projects reuse module names)."""
    for n in ("simulate", "features", "train", "synth_voice"):
        sys.modules.pop(n, None)
    sys.path.insert(0, str(ROOT / folder))
    try:
        spec = importlib.util.spec_from_file_location(f"{folder}_train", ROOT / folder / "train.py")
        mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    finally:
        sys.path.pop(0)
    return mod


stress_train = load_project("01_stress_hrv")
sleep_mod = load_project("02_sleep_staging")
from common.hrv import hrv_features
from coach import Sample, CoachState, decide, morning_brief, render

FS = 64
FEATS = stress_train.FEATS
START = datetime(2026, 12, 9, 9, 0)
# (state, minutes, in_conversation)
SCRIPT = [("rest", 35, 0), ("stress", 25, 0), ("rest", 30, 0), ("stress", 8, 0),
          ("rest", 27, 0), ("stress", 15, 1), ("stress", 10, 0), ("rest", 30, 0)]


def day_peaks(seed=77):
    rng = np.random.default_rng(seed)
    hr0, var0 = 66.0, 0.06
    peaks, labels, t0 = [], [], 0.0
    for state, mins, conv in SCRIPT:
        hr = hr0 + (13 if state == "stress" else 0) + rng.normal(0, 1)
        var = var0 * (0.55 if state == "stress" else 1.0)
        sig = nk.ppg_simulate(duration=mins * 60, sampling_rate=FS, heart_rate=hr, ibi_randomness=var,
                              frequency_modulation=0.2, motion_amplitude=0.3, random_state=int(rng.integers(1e9)))
        pk = np.asarray(nk.ppg_findpeaks(sig, sampling_rate=FS)["PPG_Peaks"]) / FS + t0
        peaks.append(pk); t0 += mins * 60
        labels += [(state, conv)] * mins
    return np.concatenate(peaks), labels


def main():
    print("training stress model on simulated cohort ...")
    df = stress_train.build_dataset()
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    pdf = stress_train.personalise(df)
    model.fit(pdf[FEATS], pdf.label)

    peaks, labels = day_peaks()
    rows = []
    for m in range(2, len(labels)):                   # 120 s window ending at minute m
        mask = (peaks >= (m - 2) * 60) & (peaks < m * 60)
        rows.append({"minute": m, **hrv_features(np.diff(peaks[mask]))})
    feats = pd.DataFrame(rows).dropna()
    base = feats[feats.minute <= 30][FEATS].mean()     # calibration: first half hour is rest
    prob = model.predict_proba(feats[FEATS] / base)[:, 1]

    st, window, samples, nudges = CoachState(), [], [], []
    for (_, r), p in zip(feats.iterrows(), prob):
        m = int(r.minute)
        s = Sample(START + timedelta(minutes=m), float(p), bool(labels[m - 1][1]))
        window.append(s); samples.append(s)
        n = decide(window, st)
        if n:
            nudges.append({"t": n.t.isoformat(), "kind": n.kind, "text": render(n), "channel": n.channel})
            print(f"{n.t:%H:%M}  NUDGE -> {n.text}")

    print("sleep model ...")
    sm = sleep_mod
    nights = pd.concat([sm.night_frame(2000 + n) for n in range(7)], ignore_index=True)
    X = [c for c in nights.columns if c not in ("night", "y")]
    clf = HistGradientBoostingClassifier(max_depth=4, max_iter=150, random_state=0)
    tr, te = nights[nights.night != 2006], nights[nights.night == 2006]
    clf.fit(tr[X], tr.y); pred = clf.predict(te[X])
    asleep = (pred != 0).mean() * len(pred) * 30 / 3600
    deep = float((pred == 2).sum() / max((pred != 0).sum(), 1))
    sleep_info = {"hours_asleep": round(float(asleep), 1), "deep_fraction": round(deep, 2),
                  "rem_fraction": round(float((pred == 3).sum() / max((pred != 0).sum(), 1)), 2)}
    mb = morning_brief(sleep_info["hours_asleep"], sleep_info["deep_fraction"], START)
    if mb:
        nudges.insert(0, {"t": mb.t.isoformat(), "kind": mb.kind, "text": mb.text, "channel": mb.channel})
        print(f"{mb.t:%H:%M}  BRIEF -> {mb.text}")

    state = {"disclaimer": "Synthetic demo data. Wellness only, not medical.",
             "samples": [{"t": s.t.isoformat(), "stress": round(s.stress, 3), "in_conversation": s.in_conversation} for s in samples],
             "nudges": nudges, "sleep": sleep_info,
             "voice": {"note": "voice arousal model: see 03_voice_arousal; plug a live feed here"}}
    json.dump(state, open(pathlib.Path(__file__).parent / "state.json", "w"), indent=1)
    print("wrote state.json:", len(samples), "samples,", len(nudges), "messages")


if __name__ == "__main__":
    main()
