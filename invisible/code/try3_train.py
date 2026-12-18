"""Try 3: let the computer design the pattern.
A texture lives on a pair of thick glasses frames (lenses stay clear, so your eyes still show).
We render it onto each face using the face's eye positions, ask YuNet how sure it is there's a face,
and nudge the texture's pixels to make YuNet less sure. Repeat a few thousand times.
Random jitter (size, angle, position, brightness) every step so it doesn't depend on a perfect fit.

Train: faces 01-20 + hero.  Held-out test: faces 21-30 (never seen in training).
"""
import os, sys, glob, json, time, argparse
import cv2, numpy as np, torch, torch.nn.functional as F, onnx
from onnx2torch import convert
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from detectors import SCRFD

H = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(H, '..')
ap = argparse.ArgumentParser()
ap.add_argument('--steps', type=int, default=2000)
ap.add_argument('--region', default='glasses')   # glasses | glasses+forehead
ap.add_argument('--tag', default='v1')
ap.add_argument('--tv', type=float, default=2.5)
ap.add_argument('--batch', type=int, default=8)
ap.add_argument('--targets', default='yunet')   # comma list: yunet,scrfd
args = ap.parse_args()
torch.manual_seed(0); np.random.seed(0)
dev = 'mps' if torch.backends.mps.is_available() else 'cpu'

# ---------- target model: YuNet in PyTorch ----------
yunet = convert(onnx.load(os.path.join(R, 'models/yunet.onnx'))).eval().to(dev)
for p in yunet.parameters(): p.requires_grad_(False)

def face_scores(x):
    """x: (B,3,640,640) BGR 0..255. Returns per-anchor face scores (B, N) like OpenCV: sqrt(cls*obj)."""
    o = yunet(x)
    cls = torch.cat([o[0], o[1], o[2]], 1)[..., 0]; obj = torch.cat([o[3], o[4], o[5]], 1)[..., 0]
    return torch.sqrt(cls.clamp(1e-6, 1) * obj.clamp(1e-6, 1))

TARGETS = args.targets.split(',')
if 'scrfd' in TARGETS:
    scrfd = convert(onnx.load(os.path.join(R, 'models/scrfd_10g.onnx'))).eval().to(dev)
    for p in scrfd.parameters(): p.requires_grad_(False)

def scrfd_scores(x):
    """Same preprocessing as detectors.SCRFD: 512 -> 640 resize, RGB, (x-127.5)/128. Returns (B, N)."""
    out = []
    for xi in x:
        r = F.interpolate(xi[None], size=(640, 640), mode='bilinear', align_corners=False)
        r = (r.flip(1) - 127.5) / 128
        o = scrfd(r)
        out.append(torch.cat([o[0], o[1], o[2]], 0)[:, 0])
    return torch.stack(out)

# ---------- faces + landmarks ----------
det = SCRFD()
names = [f'face{i:02d}.png' for i in range(1, 31)] + ['hero.png']
def path(n): return os.path.join(R, 'faces', 'hero.png' if n == 'hero.png' else f'clean/{n}')
imgs, kps = {}, {}
for n in names:
    im = cv2.imread(path(n)); im = cv2.resize(im, (512, 512)) if im.shape[0] != 512 else im
    imgs[n] = im; kps[n] = det.landmarks(im)
train = [f'face{i:02d}.png' for i in range(1, 21)] + ['hero.png']
test = [f'face{i:02d}.png' for i in range(21, 31)]

# ---------- the wearable region, in face units (origin between the eyes, 1 unit = eye distance) ----------
TW, TH = 192, 96                 # texture resolution
UX, UY = 1.25, 0.75              # texture covers x in [-UX,UX], y in [-UY,UY] (glasses) ...
if args.region == 'glasses+forehead':
    UY_TOP = 1.45                # ... and up to the forehead when allowed
else:
    UY_TOP = UY

def region_mask():
    ys = torch.linspace(-UY_TOP, UY, TH).view(-1, 1).expand(TH, TW)
    xs = torch.linspace(-UX, UX, TW).view(1, -1).expand(TH, TW)
    m = torch.zeros(TH, TW)
    for cx in (-0.5, 0.5):  # two thick frames around the eyes, lens holes left clear
        outer = ((xs - cx).abs() < 0.50) & (ys.abs() < 0.38)
        inner = ((xs - cx).abs() < 0.27) & ((ys + 0.02).abs() < 0.17)
        m[outer & ~inner] = 1
    m[((xs).abs() < 0.12) & (ys > -0.30) & (ys < -0.05)] = 1             # bridge
    m[((xs.abs() > 0.95) & (xs.abs() < 1.2)) & (ys > -0.25) & (ys < -0.05)] = 1  # temples
    if args.region == 'glasses+forehead':
        m[(xs.abs() < 0.95) & (ys < -0.55) & (ys > -1.40)] = 1          # forehead band
    return m
MASK = region_mask().to(dev)

def make_grid(kp, jitter):
    """Image pixel -> texture coords for one face (512x512 image)."""
    le, re = kp[0], kp[1]; c = (le + re) / 2; v = re - le; d = np.linalg.norm(v); ang = np.arctan2(v[1], v[0])
    if jitter:
        d *= np.random.uniform(0.92, 1.08); ang += np.radians(np.random.uniform(-6, 6))
        c = c + np.random.uniform(-0.04, 0.04, 2) * d
    ex = np.array([np.cos(ang), np.sin(ang)]); ey = np.array([-ex[1], ex[0]])
    yy, xx = np.mgrid[0:512, 0:512].astype(np.float32)
    px, py = xx - c[0], yy - c[1]
    u = (px * ex[0] + py * ex[1]) / d; w = (px * ey[0] + py * ey[1]) / d
    gx = u / UX; gy = (w - (UY - UY_TOP) / 2) / ((UY + UY_TOP) / 2)
    return torch.from_numpy(np.stack([gx, gy], -1)).float().to(dev)

def render(base, tex, grid, bright=1.0):
    """base (3,512,512) BGR 0..255 ; tex (3,TH,TW) 0..1 ; returns patched image."""
    g = grid.unsqueeze(0).to(dev)
    t = F.grid_sample(tex.unsqueeze(0), g, align_corners=True, padding_mode='zeros')[0]
    m = F.grid_sample(MASK.view(1, 1, TH, TW), g, align_corners=True, padding_mode='zeros')[0]
    return base * (1 - m) + (t * 255 * bright).clamp(0, 255) * m

def to_640(x):  # OpenCV runs YuNet at the image's own size (512); checked: identical scores
    return x

base = {n: torch.from_numpy(imgs[n]).permute(2, 0, 1).float().to(dev) for n in names}

# ---------- optimise ----------
logit = torch.randn(3, TH, TW, device=dev) * 0.5
logit.requires_grad_(True)
opt = torch.optim.Adam([logit], lr=0.05)
log = []
t0 = time.time()
for step in range(args.steps + 1):
    tex = torch.sigmoid(logit)
    batch = []
    for n in np.random.choice(train, args.batch, replace=False):
        b = base[n] * np.random.uniform(0.85, 1.15)
        batch.append(render(b, tex, make_grid(kps[n], True), np.random.uniform(0.85, 1.15)))
    x = to_640(torch.stack(batch).clamp(0, 255))
    s = face_scores(x)
    det_loss = s.topk(5, dim=1).values.mean()         # the most confident anchors per image
    if 'scrfd' in TARGETS:
        s2 = scrfd_scores(x)
        det_loss = det_loss + 1.5 * s2.topk(5, dim=1).values.mean()
    tv = (tex[:, 1:] - tex[:, :-1]).abs().mean() + (tex[:, :, 1:] - tex[:, :, :-1]).abs().mean()
    loss = det_loss + args.tv * 0.01 * tv
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 50 == 0:
        mx = s.max(1).values.detach()
        still = int((mx >= 0.9).sum())
        if 'scrfd' in TARGETS: still = (still, int((s2.max(1).values >= 0.5).sum()))
        log.append({'step': step, 'mean_top_score': float(det_loss), 'still_found_train': still, 't': round(time.time() - t0, 1)})
        print(log[-1], flush=True)
        np.save(os.path.join(R, f'results/try3_{args.tag}_tex_{step:05d}.npy'), tex.detach().cpu().numpy())

# ---------- save the final pattern + patched images ----------
tex = torch.sigmoid(logit).detach()
os.makedirs(os.path.join(R, f'out/try3_{args.tag}'), exist_ok=True)
cv2.imwrite(os.path.join(R, f'out/try3_{args.tag}/pattern.png'),
            (np.concatenate([tex.cpu().numpy().transpose(1, 2, 0), MASK.cpu().numpy()[..., None]], -1) * 255).astype(np.uint8))
for n in names:
    x = render(base[n], tex, make_grid(kps[n], False)).clamp(0, 255).round().byte().permute(1, 2, 0).cpu().numpy()
    cv2.imwrite(os.path.join(R, f'out/try3_{args.tag}/{n}'), x)
json.dump({'args': vars(args), 'train': train, 'test': test, 'log': log}, open(os.path.join(R, f'results/try3_{args.tag}_train.json'), 'w'), indent=1)
print('done', time.time() - t0)
