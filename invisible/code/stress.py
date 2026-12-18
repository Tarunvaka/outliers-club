"""Stress tests for the trained pattern: does it survive the camera being a bit different?
Usage: stress.py out/<folder> <tag>
- yunet_strict: YuNet with the cutoff lowered from 0.9 (OpenCV default) to 0.5, i.e. a much more suspicious camera
- smaller: photo shrunk to 60% (person further away)
- rotated: head tilted 10 degrees
- jpeg: saved as a JPEG at quality 50 (the toaster lesson)
- blur: slight camera blur
"""
import os, sys, json, cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from detectors import YuNet, SCRFD, Haar, MTCNN, found
H = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(H, '..')
folder, tag = sys.argv[1], sys.argv[2]
gt = json.load(open(os.path.join(R, 'results/gt.json')))
names = [f'face{i:02d}.png' for i in range(1, 31)]

def smaller(im, g):
    s = 0.6; x = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    c = np.full_like(im, 0); c[:x.shape[0], :x.shape[1]] = x; c[x.shape[0]:, :] = im[-1:, :]  # keep a plain border
    return c, [v * s for v in g]
def rotated(im, g):
    M = cv2.getRotationMatrix2D((256, 256), 10, 1); x = cv2.warpAffine(im, M, (512, 512), borderMode=cv2.BORDER_REFLECT)
    pts = np.array([[g[0], g[1]], [g[2], g[1]], [g[0], g[3]], [g[2], g[3]]]); p = (M[:, :2] @ pts.T).T + M[:, 2]
    return x, [p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()]
def jpeg(im, g):
    ok, b = cv2.imencode('.jpg', im, [cv2.IMWRITE_JPEG_QUALITY, 50]); return cv2.imdecode(b, 1), g
def blur(im, g): return cv2.GaussianBlur(im, (0, 0), 1.5), g
def same(im, g): return im, g

TESTS = {'as_is': same, 'smaller': smaller, 'rotated': rotated, 'jpeg': jpeg, 'blur': blur}
DET = {'yunet': YuNet(), 'yunet_strict': YuNet(0.5), 'scrfd': SCRFD(), 'haar': Haar(), 'mtcnn': MTCNN()}
out = {}
for tname, fn in TESTS.items():
    out[tname] = {}
    for dn, d in DET.items():
        cnt = 0
        for n in names:
            im, g = fn(cv2.imread(os.path.join(R, folder, n)), gt[n])
            cnt += found(d(im), g)
        out[tname][dn] = cnt
    print(tname, out[tname], flush=True)
json.dump(out, open(os.path.join(R, f'results/stress_{tag}.json'), 'w'), indent=1)
