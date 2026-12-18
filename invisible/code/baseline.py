"""Baseline: every detector on the 30 clean faces. Saves the 'true' face box (SCRFD on clean image) as ground truth."""
import os, sys, glob, json, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from detectors import all_detectors, found
H = os.path.dirname(os.path.abspath(__file__))
files = sorted(glob.glob(os.path.join(H, '../faces/clean/*.png'))) + [os.path.join(H, '../faces/hero.png')]
D = all_detectors(); gt = {}; res = {k: {} for k in D}
for f in files:
    im = cv2.imread(f); n = os.path.basename(f)
    b = D['scrfd'](im); b = max(b, key=lambda x: (x[2]-x[0])*(x[3]-x[1]))
    gt[n] = [float(v) for v in b[:4]]
    for k, d in D.items():
        res[k][n] = found(d(im), gt[n])
json.dump(gt, open(os.path.join(H, '../results/gt.json'), 'w'), indent=1)
summ = {k: sum(v[n] for n in v if n.startswith('face')) for k, v in res.items()}
json.dump({'per_image': res, 'found_of_30': summ, 'hero': {k: res[k]['hero.png'] for k in D}}, open(os.path.join(H, '../results/baseline.json'), 'w'), indent=1)
print(summ, {k: res[k]['hero.png'] for k in D})
