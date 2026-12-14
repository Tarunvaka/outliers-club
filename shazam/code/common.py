"""Shared bits for the test versions (v1-v3)."""
import numpy as np, librosa
from scipy import ndimage

SR = 11025  # phones and Shazam don't need more than this


def load(path):
    y, _ = librosa.load(path, sr=SR, mono=True)
    return y.astype(np.float32)


def spectrogram(y, n_fft=1024, hop=256):
    """A picture of the sound: time across, pitch up, brightness = loudness."""
    S = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop, window="hann"))
    return np.log1p(S * 10)  # (freq bins, frames)


def peaks(S, size=(15, 15), min_db=None):
    """The star map: points louder than everything around them."""
    local_max = ndimage.maximum_filter(S, size=size) == S
    floor = np.percentile(S, 80) if min_db is None else min_db
    f, t = np.nonzero(local_max & (S > floor))
    return f, t
