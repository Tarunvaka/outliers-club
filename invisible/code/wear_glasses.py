"""Put the trained glasses on your own photo and see which detectors still find a face.
  python wear_glasses.py my_photo.jpg            (uses the v2 glasses: trained against YuNet + SCRFD)
  python wear_glasses.py my_photo.jpg --v1       (the v1 glasses: trained against YuNet only)
Works best on a front-facing photo where the face is about half the picture's height."""
import os, sys, cv2, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from detectors import all_detectors
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
src = sys.argv[1]; v1 = '--v1' in sys.argv
tex = np.load(os.path.join(R, 'results/patterns', 'glasses_v1_vs_yunet.npy' if v1 else 'glasses_v2_vs_yunet_and_scrfd.npy'))
UX, UY, TH, TW = 1.25, 0.75, 96, 192
ys = torch.linspace(-UY, UY, TH).view(-1, 1).expand(TH, TW); xs = torch.linspace(-UX, UX, TW).view(1, -1).expand(TH, TW); m = torch.zeros(TH, TW)
for c in (-0.5, 0.5):
    m[(((xs - c).abs() < 0.50) & (ys.abs() < 0.38)) & ~(((xs - c).abs() < 0.27) & ((ys + 0.02).abs() < 0.17))] = 1
m[(xs.abs() < 0.12) & (ys > -0.30) & (ys < -0.05)] = 1; m[((xs.abs() > 0.95) & (xs.abs() < 1.2)) & (ys > -0.25) & (ys < -0.05)] = 1
im = cv2.imread(src); s = 512 / max(im.shape[:2]); im = cv2.resize(im, (round(im.shape[1] * s), round(im.shape[0] * s)))
D = all_detectors(); kp = D['scrfd'].landmarks(im)
le, re = kp[0], kp[1]; c = (le + re) / 2; v = re - le; d = np.linalg.norm(v); ex = v / d; ey = np.array([-ex[1], ex[0]])
yy, xx = np.mgrid[0:im.shape[0], 0:im.shape[1]].astype(np.float32); px, py = xx - c[0], yy - c[1]
g = torch.from_numpy(np.stack([(px * ex[0] + py * ex[1]) / d / UX, (px * ey[0] + py * ey[1]) / d / UY], -1)).float()[None]
t = F.grid_sample(torch.from_numpy(tex)[None], g, align_corners=True)[0]; mm = F.grid_sample(m[None, None], g, align_corners=True)[0]
b = torch.from_numpy(im).permute(2, 0, 1).float(); out = (b * (1 - mm) + t * 255 * mm).clamp(0, 255).round().byte().permute(1, 2, 0).numpy()
dst = os.path.splitext(src)[0] + '_glasses.png'; cv2.imwrite(dst, out); print('saved', dst)
for k, det in D.items(): print(f'{k:6s} before: {len(det(im))} face(s)   after: {len(det(out))} face(s)')
