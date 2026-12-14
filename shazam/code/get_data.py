"""Download the 50 test songs and the cafe noise (free Mixkit audio, not included in this repo).

usage: python get_data.py
"""
import json, os, urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SONGS = json.load(open(f"{ROOT}/songs/songs.json"))
NOISE = [444, 366, 453, 452, 454, 360]  # Mixkit cafe / crowd sound effects


def get(url, path):
    if os.path.exists(path):
        return
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req) as r, open(path, "wb") as f:
        f.write(r.read())
    print("got", os.path.basename(path))


os.makedirs(f"{ROOT}/noise", exist_ok=True)
for s in SONGS:
    get(f"https://assets.mixkit.co/music/{s['id']}/{s['id']}.mp3", f"{ROOT}/songs/{s['id']}.mp3")
for i in NOISE:
    get(f"https://assets.mixkit.co/active_storage/sfx/{i}/{i}-preview.mp3", f"{ROOT}/noise/cafe_{i}.mp3")
print("done:", len(SONGS), "songs,", len(NOISE), "noise files")
