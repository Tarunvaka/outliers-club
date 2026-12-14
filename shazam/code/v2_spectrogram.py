"""v2: turn sound into a picture (spectrogram), then slide the clip's picture
along every song's picture and find where they look most alike."""
import numpy as np
from scipy import signal
from common import load, spectrogram

BINS = 460  # keep up to ~5 kHz


def norm(S):
    S = S[:BINS]
    return S - S.mean(axis=1, keepdims=True)


def build(paths):
    return {sid: norm(spectrogram(load(p))) for sid, p in paths.items()}


def query(index, clip_path):
    C = norm(spectrogram(load(clip_path)))
    C /= np.linalg.norm(C) + 1e-9
    w = C.shape[1]
    best = {}
    for sid, S in index.items():
        # correlate every pitch row, add them up: one score per time offset
        hits = signal.fftconvolve(S, C[:, ::-1], mode="valid", axes=1).sum(axis=0)
        energy = np.sqrt(signal.fftconvolve((S ** 2).sum(0), np.ones(w), mode="valid").clip(1e-9))
        best[sid] = float(np.max(hits / energy))
    return max(best, key=best.get), best
