"""Try 2: CV Dazzle-style face paint (Adam Harvey, 2010). Bold asymmetric blocks over the
nose bridge, one eye area and the cheeks. The idea: break the light/dark pattern old detectors look for.
The same design is mapped onto every face using its eye/nose landmarks."""
import os, sys, glob, json, cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from detectors import all_detectors, found
H = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(H, '../out/try2'); os.makedirs(OUT, exist_ok=True)

# Face coordinates: origin between the eyes, unit = eye distance, x to the right, y down.
DESIGN = [  # (polygon, BGR colour)
    ([(-1.05, -0.75), (-0.45, -0.95), (0.95, 0.55), (0.45, 0.80)], (20, 20, 20)),      # black slash across nose bridge
    ([(0.15, -0.65), (1.15, -0.55), (1.05, 0.10), (0.30, -0.05)], (235, 235, 235)),     # white block over right eye area
    ([(-1.15, 0.20), (-0.40, 0.45), (-0.95, 1.05)], (20, 20, 20)),                      # black triangle on left cheek
    ([(-0.55, -1.45), (0.45, -1.25), (0.00, -0.80)], (40, 40, 200)),                    # red triangle on forehead
    ([(0.55, 0.45), (1.10, 0.35), (1.00, 0.85)], (235, 235, 235)),                      # white chip on right cheek
]

def paint(bgr, kps, design=DESIGN, alpha=0.92):
    le, re = kps[0], kps[1]; c = (le + re) / 2; ex = re - le; d = np.linalg.norm(ex); ex = ex / d
    ey = np.array([-ex[1], ex[0]])
    layer = bgr.copy()
    for poly, col in design:
        pts = np.array([c + d * (x * ex + y * ey) for x, y in poly], np.int32)
        cv2.fillPoly(layer, [pts], col, lineType=cv2.LINE_AA)
    out = cv2.addWeighted(layer, alpha, bgr, 1 - alpha, 0)
    return out

if __name__ == '__main__':
    gt = json.load(open(os.path.join(H, '../results/gt.json')))
    D = all_detectors()
    files = sorted(glob.glob(os.path.join(H, '../faces/clean/*.png'))) + [os.path.join(H, '../faces/hero.png')]
    res = {k: {} for k in D}
    for f in files:
        n = os.path.basename(f); im = cv2.imread(f); x = paint(im, D['scrfd'].landmarks(im))
        cv2.imwrite(os.path.join(OUT, n), x)
        for k, det in D.items():
            res[k][n] = found(det(x), gt[n])
    summ = {k: sum(v for n, v in res[k].items() if n.startswith('face')) for k in D}
    json.dump({'found_of_30': summ, 'hero': {k: res[k]['hero.png'] for k in D}, 'per_image': res},
              open(os.path.join(H, '../results/try2.json'), 'w'), indent=1)
    print(summ, 'hero:', {k: res[k]['hero.png'] for k in D})
