"""v1, the dumb way: slide the raw sound wave of the clip along every song
and see where the wiggles line up best."""
import numpy as np
from scipy import signal
from common import load


def build(paths):
    return {sid: load(p) for sid, p in paths.items()}


def query(index, clip_path):
    clip = load(clip_path)
    clip = (clip - clip.mean()) / (np.linalg.norm(clip) + 1e-9)
    ones = np.ones(len(clip), np.float32)
    best = {}
    for sid, song in index.items():
        hits = signal.fftconvolve(song, clip[::-1], mode="valid")
        energy = np.sqrt(signal.fftconvolve(song ** 2, ones, mode="valid").clip(1e-9))
        best[sid] = float(np.max(np.abs(hits) / energy))
    return max(best, key=best.get), best
