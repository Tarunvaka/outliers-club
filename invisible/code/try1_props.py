"""Try 1: what everyone thinks works. Sunglasses, cap, mask, and all three at once."""
import os, sys, glob, json, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from detectors import all_detectors, found
from props import wear
H = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(H, '../out/try1'); os.makedirs(OUT, exist_ok=True)
gt = json.load(open(os.path.join(H, '../results/gt.json')))
D = all_detectors()
SETS = {'sunglasses': ['sunglasses'], 'cap': ['cap'], 'mask': ['mask'], 'all3': ['cap', 'mask', 'sunglasses']}
files = sorted(glob.glob(os.path.join(H, '../faces/clean/*.png'))) + [os.path.join(H, '../faces/hero.png')]
res = {s: {k: {} for k in D} for s in SETS}
for f in files:
    n = os.path.basename(f); im = cv2.imread(f); kps = D['scrfd'].landmarks(im)
    for s, items in SETS.items():
        x = wear(im, kps, items); cv2.imwrite(os.path.join(OUT, f'{s}_{n}'), x)
        for k, d in D.items():
            res[s][k][n] = found(d(x), gt[n])
summ = {s: {k: sum(v for n, v in res[s][k].items() if n.startswith('face')) for k in D} for s in SETS}
json.dump({'found_of_30': summ, 'hero': {s: {k: res[s][k]['hero.png'] for k in D} for s in SETS}, 'per_image': res},
          open(os.path.join(H, '../results/try1.json'), 'w'), indent=1)
for s in SETS: print(s, summ[s], 'hero:', {k: res[s][k]['hero.png'] for k in D})
