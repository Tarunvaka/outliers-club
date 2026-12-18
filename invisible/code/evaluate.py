"""Run all 4 detectors on a folder of patched faces. Usage: evaluate.py out/<folder> <name>"""
import os, sys, glob, json, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from detectors import all_detectors, found
H = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(H, '..')
folder, tag = sys.argv[1], sys.argv[2]
gt = json.load(open(os.path.join(R, 'results/gt.json'))); D = all_detectors()
res = {k: {} for k in D}; score = {}
for n in [f'face{i:02d}.png' for i in range(1, 31)] + ['hero.png']:
    p = os.path.join(R, folder, n)
    if not os.path.exists(p): continue
    im = cv2.imread(p)
    for k, d in D.items():
        b = d(im); res[k][n] = found(b, gt[n])
summ = {k: {'all30': sum(v for n, v in res[k].items() if n.startswith('face')),
            'train_1_20': sum(v for n, v in res[k].items() if n.startswith('face') and int(n[4:6]) <= 20),
            'heldout_21_30': sum(v for n, v in res[k].items() if n.startswith('face') and int(n[4:6]) > 20),
            'hero': res[k].get('hero.png')} for k in D}
json.dump({'folder': folder, 'summary': summ, 'per_image': res}, open(os.path.join(R, f'results/eval_{tag}.json'), 'w'), indent=1)
for k in D: print(k, summ[k])
