"""Make the test set: a 10-second clip of every song, played in a cafe and
recorded on a phone.

Chain per clip: song -> small room echo -> real cafe crowd noise -> phone mic
(tinny band, light compression, hiss). Everything is seeded, so it rebuilds
exactly the same.

usage: python make_clips.py [--secs 10] [--snr 0] [--speed 1.0] [--tag main]
"""
import argparse, json, os
import numpy as np, librosa, soundfile as sf
from scipy import signal

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SR = 44100


def load(path, sr=SR):
    y, _ = librosa.load(path, sr=sr, mono=True)
    return y.astype(np.float32)


def rms(x):
    return float(np.sqrt(np.mean(x ** 2)) + 1e-9)


def room_echo(x, rng, rt60=0.45, wet=0.35):
    n = int(rt60 * SR)
    t = np.arange(n) / SR
    ir = rng.standard_normal(n) * np.exp(-6.9 * t / rt60)
    ir[0] = 0
    ir /= np.abs(ir).sum() / 4
    w = signal.fftconvolve(x, ir)[: len(x)]
    return (1 - wet) * x + wet * w * rms(x) / rms(w)


def phone_mic(x, rng):
    sos = signal.butter(4, [250, 6500], btype="band", fs=SR, output="sos")
    y = signal.sosfilt(sos, x)
    y = np.tanh(2.5 * y / (np.abs(y).max() + 1e-9)) / np.tanh(2.5)  # mic AGC / squash
    y += rng.standard_normal(len(y)) * 0.003  # hiss
    return y.astype(np.float32)


def cafe_noise(n, rng, files):
    out = np.zeros(n, np.float32)
    for f in rng.choice(files, size=2, replace=False):  # two layers of crowd
        z = load(f)
        while len(z) < n:
            z = np.concatenate([z, z])
        s = rng.integers(0, len(z) - n + 1)
        out += z[s : s + n] / rms(z[s : s + n])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--secs", type=float, default=10)
    ap.add_argument("--snr", type=float, default=0, help="song vs cafe, dB")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--tag", default="main")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()

    songs = json.load(open(f"{ROOT}/songs/songs.json"))
    noise_dir = f"{ROOT}/noise"
    noise_files = sorted(f"{noise_dir}/{f}" for f in os.listdir(noise_dir) if f.endswith(".mp3"))
    out_dir = f"{ROOT}/clips/{a.tag}"
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    meta = []
    for s in songs:
        y = load(f"{ROOT}/songs/{s['id']}.mp3")
        need = int(a.secs * a.speed * SR)
        start = int(rng.integers(5 * SR, len(y) - need - 5 * SR))
        x = y[start : start + need]
        if a.speed != 1.0:  # played faster, like a sped-up TikTok edit (pitch goes up too)
            x = signal.resample(x, int(len(x) / a.speed)).astype(np.float32)
        x = room_echo(x, rng)
        n = cafe_noise(len(x), rng, noise_files)
        x = x / rms(x) + n * 10 ** (-a.snr / 20)
        x = phone_mic(x, rng)
        x = 0.9 * x / np.abs(x).max()
        sf.write(f"{out_dir}/{s['id']}.wav", x, SR)
        meta.append(dict(id=s["id"], start=start / SR))
    json.dump(dict(args=vars(a), clips=meta), open(f"{out_dir}/meta.json", "w"), indent=1)
    print(f"{len(meta)} clips -> {out_dir}")


if __name__ == "__main__":
    main()
