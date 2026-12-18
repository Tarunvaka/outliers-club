"""Put real accessories on a face, positioned from the face's 5 landmarks (eyes, nose, mouth)."""
import os, cv2, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); P = os.path.join(H, '../props')
_cache = {}

def load(name):
    if name not in _cache:
        _cache[name] = cv2.imread(os.path.join(P, name + '_cut.png'), cv2.IMREAD_UNCHANGED)
    return _cache[name]

def paste(bgr, rgba, cx, cy, width, angle):
    """Paste rgba centred at (cx,cy), scaled to width px, rotated by angle (deg)."""
    h, w = rgba.shape[:2]; s = width / w
    M = cv2.getRotationMatrix2D((w / 2, h / 2), -angle, s)
    M[0, 2] += cx - w / 2; M[1, 2] += cy - h / 2
    warped = cv2.warpAffine(rgba, M, (bgr.shape[1], bgr.shape[0]), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))
    a = warped[..., 3:4].astype(np.float32) / 255
    out = bgr.astype(np.float32) * (1 - a) + warped[..., :3].astype(np.float32) * a
    return out.clip(0, 255).astype(np.uint8)

def wear(bgr, kps, items):
    le, re, nose, ml, mr = kps
    eye = (le + re) / 2; d = np.linalg.norm(re - le)
    ang = np.degrees(np.arctan2(re[1] - le[1], re[0] - le[0]))
    up = np.array([np.sin(np.radians(ang)), -np.cos(np.radians(ang))])  # unit vector pointing up the face
    out = bgr.copy()
    if 'cap' in items:
        c = eye + up * d * 1.25
        out = paste(out, load('cap'), c[0], c[1], d * 3.3, ang)
    if 'mask' in items:
        mouth = (ml + mr) / 2; c = (nose * 0.35 + mouth * 0.65) + up * d * 0.05
        out = paste(out, load('mask'), c[0], c[1], d * 3.0, ang)
    if 'sunglasses' in items:
        c = eye + up * d * 0.05
        out = paste(out, load('sunglasses'), c[0], c[1], d * 2.45, ang)
    return out
