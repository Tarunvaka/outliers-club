"""Score every version on a clip set. Saves results/<tag>_<version>.json.

usage: python run_test.py --tag main --versions v1,v2,v3,v4 [--secs 10]
"""
import argparse, json, os, time, importlib
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class V4:
    """Adapter so shazam.py runs through the same test loop."""
    def __init__(self):
        import shazam
        self.m = shazam

    def build(self, paths):
        db = self.m.Database()
        for sid, p in paths.items():
            db.add(p, name=sid)
        return db

    def query(self, db, clip_path):
        name, votes, margin, _ = db.identify(self.m.load_audio(clip_path))
        return name, {"votes": votes, "margin": margin}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="main")
    ap.add_argument("--versions", default="v1,v2,v3,v4")
    ap.add_argument("--secs", type=float, default=0, help="cut clips to this many seconds (0 = full)")
    a = ap.parse_args()

    songs = json.load(open(f"{ROOT}/songs/songs.json"))
    paths = {s["id"]: f"{ROOT}/songs/{s['id']}.mp3" for s in songs}
    clip_dir = f"{ROOT}/clips/{a.tag}"
    clips = [f"{clip_dir}/{s['id']}.wav" for s in songs]
    if a.secs:
        import soundfile as sf
        cut_dir = f"{clip_dir}_{a.secs:g}s"
        os.makedirs(cut_dir, exist_ok=True)
        for c in clips:
            y, sr = sf.read(c)
            sf.write(f"{cut_dir}/{os.path.basename(c)}", y[: int(a.secs * sr)], sr)
        clips = [f"{cut_dir}/{os.path.basename(c)}" for c in clips]
    tag = a.tag + (f"_{a.secs:g}s" if a.secs else "")
    os.makedirs(f"{ROOT}/results", exist_ok=True)

    for v in a.versions.split(","):
        mod = V4() if v == "v4" else importlib.import_module(
            {"v1": "v1_wave", "v2": "v2_spectrogram", "v3": "v3_peaks"}[v])
        t0 = time.time()
        index = mod.build(paths)
        build_s = time.time() - t0
        rows, right, qt = [], 0, []
        for s, c in zip(songs, clips):
            t0 = time.time()
            guess, info = mod.query(index, c)
            qt.append(time.time() - t0)
            ok = guess == s["id"]
            right += ok
            if isinstance(info, dict) and "votes" not in info:  # v1-v3: keep top-3 scores
                top = sorted(info.items(), key=lambda kv: -kv[1])[:3]
                info = {"top3": top}
            rows.append(dict(id=s["id"], title=s["title"], guess=guess, ok=bool(ok), info=info))
        out = dict(version=v, tag=tag, score=right, total=len(songs),
                   build_s=round(build_s, 2), avg_query_s=round(float(np.mean(qt)), 3), rows=rows)
        json.dump(out, open(f"{ROOT}/results/{tag}_{v}.json", "w"), indent=1)
        print(f"{tag:>14} {v}: {right}/{len(songs)}   query {np.mean(qt):.2f} s   build {build_s:.0f} s", flush=True)


if __name__ == "__main__":
    main()
