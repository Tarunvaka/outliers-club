"""Cut the 5 generated contact sheets (3x2 each) into 30 single portraits, 512x512."""
import os, glob, cv2, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); RAW = os.path.join(H, '../faces/raw'); OUT = os.path.join(H, '../faces/clean')
os.makedirs(OUT, exist_ok=True)

def runs(white, n):
    # find content segments between white gaps
    segs, s = [], None
    for i, w in enumerate(white):
        if not w and s is None: s = i
        if w and s is not None:
            if i - s > 100: segs.append((s, i))
            s = None
    if s is not None and len(white) - s > 100: segs.append((s, len(white)))
    return segs

k = 0
for f in sorted(glob.glob(os.path.join(RAW, 'sheet*.png'))):
    im = cv2.imread(f); g = im.min(2)
    cols = runs((g > 235).mean(0) > 0.9, 3); rows = runs((g > 235).mean(1) > 0.9, 2)
    if len(cols) != 3 or len(rows) != 2:  # fall back to even grid
        W, Hh = im.shape[1], im.shape[0]
        cols = [(i * W // 3 + 4, (i + 1) * W // 3 - 4) for i in range(3)]; rows = [(j * Hh // 2 + 4, (j + 1) * Hh // 2 - 4) for j in range(2)]
    for (y1, y2) in rows:
        for (x1, x2) in cols:
            t = im[y1 + 3:y2 - 3, x1 + 3:x2 - 3]
            s = min(t.shape[:2]); cy, cx = t.shape[0] // 2, t.shape[1] // 2
            t = t[cy - s // 2: cy - s // 2 + s, cx - s // 2: cx - s // 2 + s]
            k += 1; cv2.imwrite(os.path.join(OUT, f'face{k:02d}.png'), cv2.resize(t, (512, 512), interpolation=cv2.INTER_AREA))
print(k, 'faces')
