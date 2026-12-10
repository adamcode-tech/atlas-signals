"""Calm vs. aroused speech from timbre/prosody features, leave-one-speaker-out.

Speaker identity is the dominant source of variance in voice features (a deep
voice is not "calm"), so the key experiment is again raw vs. speaker-normalised
features, where normalisation uses separate calm calibration clips from each
speaker. Those clips are never used for training labels or scoring.
"""
import sys, pathlib, json
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from synth_voice import synth, speaker_traits
from features import voice_features

N_SPK, N_UTT, N_CAL = 16, 8, 8


def dataset():
    rows = []
    for s in range(N_SPK):
        rng = np.random.default_rng(3000 + s)
        spk = speaker_traits(rng)
        for lab in (0, 1):
            for _ in range(N_UTT):
                f = voice_features(synth(rng, spk, bool(lab)))
                if f: rows.append({"speaker": s, "label": lab, "calib": False, **f})
        cal_rng = np.random.default_rng(9000 + s)
        for _ in range(N_CAL):
            f = voice_features(synth(cal_rng, spk, False))
            if f: rows.append({"speaker": s, "label": 0, "calib": True, **f})
    return pd.DataFrame(rows)


def normalise(df, cols):
    out = df.copy()
    for s, g in df.groupby("speaker"):
        calm = g[g.calib][cols]
        out.loc[g.index, cols] = (g[cols] - calm.mean()) / (calm.std() + 1e-9)
    return out[~out.calib]


def loso(df, cols, model):
    yt, yp = [], []
    for s in df.speaker.unique():
        tr, te = df[df.speaker != s], df[df.speaker == s]
        model.fit(tr[cols], tr.label)
        yp += list(model.predict_proba(te[cols])[:, 1]); yt += list(te.label)
    yt, yp = np.array(yt), np.array(yp)
    return {"f1": round(f1_score(yt, yp > .5), 3), "auc": round(roc_auc_score(yt, yp), 3)}


if __name__ == "__main__":
    out = pathlib.Path(__file__).parent / "results"; out.mkdir(exist_ok=True)
    df = dataset(); cols = [c for c in df.columns if c not in ("speaker", "label", "calib")]
    scored = df[~df.calib]
    print(len(scored), "scored clips,", df.speaker.nunique(), "speakers")
    res = {}
    for setting, d in [("raw", scored), ("speaker_normalised", normalise(df, cols))]:
        for name, m in [("logreg", make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=.3))),
                        ("random_forest", RandomForestClassifier(300, random_state=0))]:
            res[f"{setting}/{name}"] = loso(d, cols, m); print(setting, name, res[f"{setting}/{name}"])
    json.dump(res, open(out / "metrics.json", "w"), indent=2)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for lab, c, n in [(0, "#2dd4bf", "calm"), (1, "#f97316", "aroused")]:
        ax[0].scatter(scored[scored.label == lab].f0_mean, scored[scored.label == lab].tilt_db, c=c, s=18, alpha=.7, label=n)
    ax[0].set(xlabel="mean F0 (Hz)", ylabel="spectral tilt proxy (dB)", title="Raw: speaker identity dominates"); ax[0].legend()
    nd = normalise(df, cols)
    for lab, c in [(0, "#2dd4bf"), (1, "#f97316")]:
        ax[1].scatter(nd[nd.label == lab].f0_mean, nd[nd.label == lab].tilt_db, c=c, s=18, alpha=.7)
    ax[1].set(xlabel="mean F0 (z vs. own calm)", ylabel="tilt (z vs. own calm)", title="Speaker-normalised")
    plt.tight_layout(); plt.savefig(out / "voice_results.png", dpi=130)
