"""Stress vs. rest from HRV, evaluated leave-one-subject-out (LOSO).

Two feature settings are compared because the effect of personalisation is the
main practical question for a wearable:
  raw       - absolute HRV features
  personal  - features divided by the mean of a separate resting calibration
              recording, which is never used for training labels or scoring
"""
import sys, pathlib, json
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import neurokit2 as nk
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score, ConfusionMatrixDisplay
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from simulate import simulate_subject, FS
from features import window_features

FEATS = ["mean_hr", "sdnn", "rmssd", "pnn50", "log_hf", "lf_hf"]
N_SUBJECTS = 24


def build_dataset() -> pd.DataFrame:
    rows = []
    for s in range(N_SUBJECTS):
        sigs = simulate_subject(seed=1000 + s)
        for state, sig in sigs.items():
            peaks = np.asarray(nk.ppg_findpeaks(sig, sampling_rate=FS)["PPG_Peaks"]) / FS
            for r in window_features(peaks):
                rows.append({"subject": s, "label": int(state == "stress"),
                             "calib": state == "calibration", **r})
    df = pd.DataFrame(rows).dropna()
    return df


def personalise(df: pd.DataFrame) -> pd.DataFrame:
    """Scale by each subject's calibration windows, then drop those windows."""
    out = df.copy()
    for s, g in df.groupby("subject"):
        base = g.loc[g.calib, FEATS].mean()
        out.loc[g.index, FEATS] = g[FEATS] / base
    return out[~out.calib]


def loso(df: pd.DataFrame, model):
    y_true, y_prob = [], []
    for s in df.subject.unique():
        tr, te = df[df.subject != s], df[df.subject == s]
        model.fit(tr[FEATS], tr.label)
        y_prob += list(model.predict_proba(te[FEATS])[:, 1])
        y_true += list(te.label)
    y_true, y_prob = np.array(y_true), np.array(y_prob)
    y_pred = (y_prob > 0.5).astype(int)
    return {"f1": f1_score(y_true, y_pred), "auc": roc_auc_score(y_true, y_prob),
            "acc": float((y_pred == y_true).mean())}, y_true, y_pred


if __name__ == "__main__":
    out = pathlib.Path(__file__).parent / "results"
    out.mkdir(exist_ok=True)
    df = build_dataset()
    print(f"{df.subject.nunique()} subjects, {(~df.calib).sum()} scored windows")
    models = {
        "logreg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "random_forest": RandomForestClassifier(300, min_samples_leaf=3, random_state=0),
    }
    results, best = {}, None
    for setting, data in [("raw", df[~df.calib]), ("personal", personalise(df))]:
        for name, m in models.items():
            r, yt, yp = loso(data, m)
            results[f"{setting}/{name}"] = {k: round(v, 3) for k, v in r.items()}
            print(f"{setting:9s}{name:14s}", results[f"{setting}/{name}"])
            if setting == "personal" and name == "logreg":
                best = (yt, yp)
    json.dump(results, open(out / "metrics.json", "w"), indent=2)

    df = df[~df.calib]
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    for lab, c, n in [(0, "#2dd4bf", "rest"), (1, "#f97316", "stress")]:
        ax[0].hist(df[df.label == lab].mean_hr, 25, alpha=.6, color=c, label=n)
        ax[1].hist(df[df.label == lab].rmssd, 25, alpha=.6, color=c, label=n)
    ax[0].set(title="Heart rate (bpm), all subjects pooled", xlabel="bpm")
    ax[1].set(title="RMSSD (ms), all subjects pooled", xlabel="ms")
    ax[0].legend()
    ConfusionMatrixDisplay.from_predictions(*best, display_labels=["rest", "stress"], ax=ax[2], colorbar=False)
    ax[2].set_title("Personalised + logistic regression (LOSO)")
    plt.tight_layout(); plt.savefig(out / "stress_results.png", dpi=130)
