"""shazam.py - song recognition from scratch.

The idea is from Avery Wang's 2003 Shazam paper:
  1. turn the sound into a spectrogram (a picture of pitch over time)
  2. keep only the loudest peaks (a "star map")
  3. join nearby peaks into pairs; each pair is a fingerprint:
     (pitch of star 1, pitch of star 2, time between them)
  4. to identify a clip, look up its fingerprints and let every match vote
     for (song, time offset). The real song gets a pile of votes at ONE offset.

usage:
  python shazam.py add songs/*.mp3          build the database
  python shazam.py identify clip.wav        name that song
  python shazam.py listen                   record 10 s from the mic (needs sounddevice)
"""
import os, sys, pickle, time
from collections import defaultdict, Counter

import numpy as np
import librosa
from scipy import ndimage

SR = 11025          # sample rate; we don't need more than ~5 kHz of sound
N_FFT = 1024        # window size of the spectrogram (~93 ms)
HOP = 256           # step between windows (~23 ms) = one "frame"
MAX_BIN = 460       # ignore pitches above ~5 kHz
PEAK_BOX = (11, 11) # a peak must be the loudest in this (pitch, time) box
FAN_OUT = 20        # pair each star with this many stars after it
PEAK_PCT = 70        # and louder than 70% of the whole picture
MIN_DT, MAX_DT = 1, 100   # how far ahead (in frames) a partner star may be
MAX_DF = 120        # and how far up or down in pitch
DB_FILE = "shazam.db"


# ---------- sound -> stars ----------

def load_audio(path):
    y, _ = librosa.load(path, sr=SR, mono=True)
    return y


def spectrogram(y):
    S = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP, window="hann"))
    return np.log1p(S[:MAX_BIN] * 10)


def find_peaks(S):
    """Points that are the loudest thing in their neighbourhood."""
    is_max = ndimage.maximum_filter(S, size=PEAK_BOX) == S
    loud = S > np.percentile(S, PEAK_PCT)
    freqs, times = np.nonzero(is_max & loud)
    order = np.argsort(times)
    return freqs[order], times[order]


# ---------- stars -> fingerprints ----------

def fingerprints(y):
    """Yield (hash, time) for every pair of nearby stars."""
    freqs, times = find_peaks(spectrogram(y))
    n = len(times)
    for i in range(n):
        f1, t1 = freqs[i], times[i]
        paired = 0
        for j in range(i + 1, n):
            dt = times[j] - t1
            if dt < MIN_DT:
                continue
            if dt > MAX_DT or paired == FAN_OUT:
                break
            f2 = freqs[j]
            if abs(int(f2) - int(f1)) > MAX_DF:
                continue
            # pack (f1, f2, dt) into one integer: 9 + 9 + 7 bits
            h = (int(f1) << 16) | (int(f2) << 7) | int(dt)
            yield h, int(t1)
            paired += 1


# ---------- the database ----------

class Database:
    def __init__(self):
        self.index = defaultdict(list)   # hash -> [(song_id, time), ...]
        self.names = {}                  # song_id -> name

    def add(self, path, name=None):
        sid = len(self.names)
        self.names[sid] = name or os.path.basename(path)
        count = 0
        for h, t in fingerprints(load_audio(path)):
            self.index[h].append((sid, t))
            count += 1
        return count

    def identify(self, y):
        """Every matching fingerprint votes for (song, offset). Most votes wins."""
        votes = Counter()
        for h, t_clip in fingerprints(y):
            for sid, t_song in self.index.get(h, ()):
                votes[(sid, t_song - t_clip)] += 1
        if not votes:
            return None, 0, 0.0, 0.0
        best_per_song = {}
        for (sid, offset), n in votes.items():
            if n > best_per_song.get(sid, (0, 0))[0]:
                best_per_song[sid] = (n, offset)
        ranked = sorted(best_per_song.items(), key=lambda kv: -kv[1][0])
        sid, (n, offset) = ranked[0]
        runner_up = ranked[1][1][0] if len(ranked) > 1 else 0
        seconds_in = offset * HOP / SR
        return self.names[sid], n, n / max(runner_up, 1), seconds_in

    def save(self, path=DB_FILE):
        with open(path, "wb") as f:
            pickle.dump((dict(self.index), self.names), f)

    @classmethod
    def load(cls, path=DB_FILE):
        db = cls()
        with open(path, "rb") as f:
            index, db.names = pickle.load(f)
        db.index = defaultdict(list, index)
        return db


# ---------- command line ----------

def record(seconds=10):
    import sounddevice as sd
    print(f"listening for {seconds} s...")
    y = sd.rec(int(seconds * SR), samplerate=SR, channels=1, dtype="float32")
    sd.wait()
    return y[:, 0]


def report(result, took):
    name, votes, margin, at = result
    if name is None or margin < 2:
        print(f"no idea. ({took:.2f} s)")
    else:
        m, s = divmod(int(at), 60)
        print(f"{name}  ({votes} matching fingerprints, {margin:.1f}x the next song, "
              f"at {m}:{s:02d}, took {took:.2f} s)")


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return
    cmd, args = argv[1], argv[2:]
    if cmd == "add":
        db = Database.load() if os.path.exists(DB_FILE) else Database()
        for p in args:
            print(f"{db.add(p):>7} fingerprints  {os.path.basename(p)}")
        db.save()
        print(f"{len(db.names)} songs, {sum(map(len, db.index.values()))} fingerprints")
    elif cmd in ("identify", "listen"):
        db = Database.load()
        y = load_audio(args[0]) if cmd == "identify" else record()
        t0 = time.time()
        result = db.identify(y)
        report(result, time.time() - t0)
    else:
        print(__doc__)


if __name__ == "__main__":
    main(sys.argv)
