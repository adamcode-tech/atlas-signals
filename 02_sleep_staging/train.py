"""Sleep staging (wake / light / deep / REM) from cardiac + motion features.

Evaluated leave-one-night-out. Temporal context (neighbouring epochs) and a
simple time-of-night feature are added because sleep stages are strongly
sequential. Metric of record: Cohen's kappa, as in the sleep literature.
"""
import sys, pathlib, json
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import uniform_filter1d
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import cohen_kappa_score, confusion_matrix, ConfusionMatrixDisplay, f1_score

from common.hrv import hrv_features
from simulate import simulate_night, STAGES

N_NIGHTS = 14
BASE = ["mean_hr", "rmssd", "sdnn", "motion"]


def night_frame(seed):
    hyp, ibis, mot = simulate_night(seed)
    rows = []
    for i, (ibi, m) in enumerate(zip(ibis, mot)):
        # 30 s is short: pool +-2 epochs (2.5 min) for HRV, keep motion local
        lo, hi = max(0, i - 2), min(len(ibis), i + 3)
        f = hrv_features(np.concatenate(ibis[lo:hi]))
        f["motion"] = m
        rows.append(f)
    df = pd.DataFrame(rows)
    df[BASE] = df[BASE].ffill().bfill()
    # per-night normalisation (the device sees the whole night)
    for c in ["mean_hr", "rmssd", "sdnn"]:
        df[c] = (df[c] - df[c].median()) / (df[c].std() + 1e-9)
    for c in BASE:                                  # temporal context
        df[c + "_ctx"] = uniform_filter1d(df[c].values, 11, mode="nearest")
    df["t_night"] = np.arange(len(df)) / len(df)
    df["night"], df["y"] = seed, hyp
    return df


if __name__ == "__main__":
    out = pathlib.Path(__file__).parent / "results"; out.mkdir(exist_ok=True)
    data = pd.concat([night_frame(2000 + n) for n in range(N_NIGHTS)], ignore_index=True)
    X = [c for c in data.columns if c not in ("night", "y")]
    yt, yp, rows = [], [], []
    for n in data.night.unique():
        tr, te = data[data.night != n], data[data.night == n]
        m = HistGradientBoostingClassifier(max_depth=4, learning_rate=0.08, max_iter=200, random_state=0)
        m.fit(tr[X], tr.y)
        p = m.predict(te[X]); yt += list(te.y); yp += list(p)
        rows.append(cohen_kappa_score(te.y, p))
    yt, yp = np.array(yt), np.array(yp)
    res = {"kappa_pooled": round(cohen_kappa_score(yt, yp), 3),
           "kappa_per_night_mean": round(float(np.mean(rows)), 3),
           "kappa_per_night_std": round(float(np.std(rows)), 3),
           "accuracy": round(float((yt == yp).mean()), 3),
           "f1_per_stage": {s: round(f, 3) for s, f in zip(STAGES, f1_score(yt, yp, average=None))}}
    print(json.dumps(res, indent=2)); json.dump(res, open(out / "metrics.json", "w"), indent=2)

    last = data[data.night == data.night.unique()[-1]]
    m = HistGradientBoostingClassifier(max_depth=4, learning_rate=0.08, max_iter=200, random_state=0)
    m.fit(data[data.night != last.night.iloc[0]][X], data[data.night != last.night.iloc[0]].y)
    pred = m.predict(last[X])
    fig, ax = plt.subplots(1, 2, figsize=(14, 4), gridspec_kw={"width_ratios": [2, 1]})
    t = np.arange(len(last)) * 30 / 3600
    order = {0: 3, 1: 1, 2: 0, 3: 2}       # plot deep at bottom, wake at top
    ax[0].step(t, [order[v] for v in last.y], where="post", label="true", color="#334155")
    ax[0].step(t, [order[v] + 0.08 for v in pred], where="post", label="predicted", color="#f97316", alpha=.8)
    ax[0].set(yticks=[0, 1, 2, 3], yticklabels=["deep", "light", "REM", "wake"], xlabel="hours since lights off",
              title="Held-out night (never seen in training)")
    ax[0].legend()
    ConfusionMatrixDisplay(confusion_matrix(yt, yp, normalize="true"), display_labels=STAGES).plot(ax=ax[1], colorbar=False, values_format=".2f")
    ax[1].set_title("Leave-one-night-out, normalised")
    plt.tight_layout(); plt.savefig(out / "sleep_results.png", dpi=130)
