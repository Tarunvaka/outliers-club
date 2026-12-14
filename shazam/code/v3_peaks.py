"""v3, the real Shazam idea: throw away everything except the loudest peaks
(a star map), then slide the clip's star map over each song's and count how
many stars land on top of each other."""
import numpy as np
from scipy import signal
from common import load, spectrogram, peaks

BINS = 460


def star_map(y):
    S = spectrogram(y)[:BINS]
    f, t = peaks(S)
    M = np.zeros(S.shape, np.float32)
    M[f, t] = 1
    return M


def build(paths):
    return {sid: star_map(load(p)) for sid, p in paths.items()}


def query(index, clip_path):
    C = star_map(load(clip_path))
    best = {}
    for sid, M in index.items():
        hits = signal.fftconvolve(M, C[::-1, ::-1], mode="valid")  # stars that line up, per offset
        best[sid] = float(np.round(hits.max()))
    return max(best, key=best.get), best
