"""Four face detectors, oldest to newest. Each returns a list of boxes [x1, y1, x2, y2, score]."""
import os
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(HERE, "..", "models")


class Haar:
    name, year = "Haar cascade", 2001

    def __init__(self):
        self.c = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    def __call__(self, bgr):
        g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        r = self.c.detectMultiScale(g, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
        return [[x, y, x + w, y + h, 1.0] for (x, y, w, h) in r]


class YuNet:
    name, year = "YuNet", 2023

    def __init__(self, thresh=0.9):
        self.d = cv2.FaceDetectorYN.create(os.path.join(MODELS, "yunet.onnx"), "", (320, 320), thresh, 0.3, 5000)

    def __call__(self, bgr):
        h, w = bgr.shape[:2]
        self.d.setInputSize((w, h))
        _, f = self.d.detect(bgr)
        if f is None:
            return []
        return [[x, y, x + bw, y + bh, s] for x, y, bw, bh, *_, s in f]


class SCRFD:
    """InsightFace SCRFD-10G: the detector in InsightFace's buffalo_l face-recognition pack."""
    name, year = "SCRFD (InsightFace)", 2021

    def __init__(self, thresh=0.5):
        import onnxruntime as ort
        self.s = ort.InferenceSession(os.path.join(MODELS, "scrfd_10g.onnx"), providers=["CPUExecutionProvider"])
        self.inp = self.s.get_inputs()[0].name
        self.t = thresh

    def __call__(self, bgr, size=640):
        h, w = bgr.shape[:2]
        sc = size / max(h, w)
        im = cv2.resize(bgr, (int(w * sc), int(h * sc)))
        pad = np.zeros((size, size, 3), np.uint8)
        pad[: im.shape[0], : im.shape[1]] = im
        blob = cv2.dnn.blobFromImage(pad, 1 / 128, (size, size), (127.5, 127.5, 127.5), swapRB=True)
        out = self.s.run(None, {self.inp: blob})
        boxes = []
        for i, stride in enumerate((8, 16, 32)):
            scores, dist, kp = out[i][:, 0], out[i + 3] * stride, out[i + 6] * stride
            n = size // stride
            yy, xx = np.mgrid[:n, :n]
            ctr = np.stack([xx, yy], -1).reshape(-1, 2).repeat(2, 0) * stride
            keep = scores >= self.t
            for c, d, s, k in zip(ctr[keep], dist[keep], scores[keep], kp[keep]):
                boxes.append([c[0] - d[0], c[1] - d[1], c[0] + d[2], c[1] + d[3], float(s)] + list((k.reshape(5, 2) + c).flatten()))
        if not boxes:
            return []
        b = np.array(boxes)
        idx = cv2.dnn.NMSBoxes(b[:, :4].tolist(), b[:, 4].tolist(), self.t, 0.4)
        self.last_kps = [(b[i, 5:] / sc).reshape(5, 2) for i in np.array(idx).flatten()]
        return [list(b[i, :4] / sc) + [b[i, 4]] for i in np.array(idx).flatten()]

    def landmarks(self, bgr):
        """5 points of the biggest face: left eye, right eye, nose, mouth left, mouth right."""
        bx = self(bgr)
        i = max(range(len(bx)), key=lambda j: (bx[j][2] - bx[j][0]) * (bx[j][3] - bx[j][1]))
        return self.last_kps[i]


class MTCNN:
    name, year = "MTCNN", 2016

    def __init__(self):
        from facenet_pytorch import MTCNN as M
        self.m = M(keep_all=True, device="cpu")

    def __call__(self, bgr):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        b, p = self.m.detect(rgb)
        if b is None:
            return []
        return [list(x) + [float(s)] for x, s in zip(b, p) if s >= 0.9]


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x2 - x1) * max(0, y2 - y1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0


def found(boxes, gt, thr=0.3):
    """Is the real face (gt box) still found?"""
    return any(iou(b, gt) >= thr for b in boxes)


def all_detectors():
    return {"haar": Haar(), "mtcnn": MTCNN(), "yunet": YuNet(), "scrfd": SCRFD()}
