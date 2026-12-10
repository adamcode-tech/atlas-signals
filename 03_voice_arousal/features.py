import numpy as np, librosa

SR = 16000


def voice_features(y: np.ndarray, sr: int = SR) -> dict:
    f0, voiced, _ = librosa.pyin(y, fmin=70, fmax=400, sr=sr, frame_length=1024)
    f0v = f0[voiced & ~np.isnan(f0)]
    if f0v.size < 10:
        return {}
    d = np.abs(np.diff(f0v))
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    S = np.abs(librosa.stft(y, n_fft=1024)) ** 2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=1024)
    lo, hi = S[(freqs < 1000)].sum(), S[(freqs >= 1000) & (freqs < 4000)].sum()
    out = {
        "f0_mean": float(f0v.mean()), "f0_cv": float(f0v.std() / f0v.mean()),
        "f0_jitter": float(d.mean() / f0v.mean()),
        "tilt_db": float(10 * np.log10((hi + 1e-12) / (lo + 1e-12))),   # spectral tilt proxy
        "centroid": float(librosa.feature.spectral_centroid(y=y, sr=sr).mean()),
        "rms_cv": float(librosa.feature.rms(y=y).std() / librosa.feature.rms(y=y).mean()),
        "voiced_ratio": float(voiced.mean()),
    }
    out.update({f"mfcc{i+1}": float(v) for i, v in enumerate(mfcc.mean(axis=1)[:8])})
    return out
