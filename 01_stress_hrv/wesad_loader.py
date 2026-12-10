"""Load the real WESAD dataset (Schmidt et al., ICMI 2018) into the same format
as the simulated windows, and export them to CSV. `train.py` does not read that
CSV yet: it still needs a loading option and a calibration split.

Download WESAD yourself (about 2 GB) from the dataset's page and unzip it so
that you have WESAD/S2/S2.pkl, WESAD/S3/S3.pkl, ...

Layout of each pickle, as documented in the dataset's readme:
  signal['wrist']['BVP']  64 Hz, shape (n, 1)   <- the PPG we use
  label                   700 Hz, 0 undefined, 1 baseline, 2 stress,
                          3 amusement, 4 meditation

STATUS: written from the documented format; NOT yet run on the real files
(they are not reachable from the sandbox this repo was built in). Run
`python wesad_loader.py /path/to/WESAD` and check the printed window counts.
"""
import pickle, sys, pathlib
import numpy as np
import neurokit2 as nk
import pandas as pd
from features import window_features

BVP_FS, LABEL_FS = 64, 700


def load_subject(pkl_path):
    with open(pkl_path, "rb") as f:
        d = pickle.load(f, encoding="latin1")
    bvp = d["signal"]["wrist"]["BVP"].ravel()
    lab = d["label"].ravel()
    # resample labels (700 Hz) to the BVP time base (64 Hz)
    idx = (np.arange(len(bvp)) * LABEL_FS / BVP_FS).astype(int).clip(0, len(lab) - 1)
    return bvp, lab[idx]


def build_dataset(root: str) -> pd.DataFrame:
    rows = []
    for i, pkl in enumerate(sorted(pathlib.Path(root).glob("S*/S*.pkl"))):
        bvp, lab = load_subject(pkl)
        for code, name in [(1, 0), (2, 1)]:        # baseline vs stress only
            seg = bvp[lab == code]
            if len(seg) < BVP_FS * 180:
                continue
            peaks = np.asarray(nk.ppg_findpeaks(seg, sampling_rate=BVP_FS)["PPG_Peaks"]) / BVP_FS
            for r in window_features(peaks):
                rows.append({"subject": i, "label": name, **r})
    return pd.DataFrame(rows).dropna()


if __name__ == "__main__":
    df = build_dataset(sys.argv[1])
    print(df.groupby(["subject", "label"]).size().unstack())
    df.to_csv("wesad_windows.csv", index=False)
