"""Download the two ONNX face detectors (they're not stored in this repo).
- YuNet (OpenCV Zoo, MIT): face_detection_yunet_2023mar.onnx
- SCRFD-10G (InsightFace buffalo_l pack, det_10g.onnx). InsightFace's pretrained models are for non-commercial research use.
Haar ships with OpenCV and MTCNN ships with facenet-pytorch."""
import os, io, zipfile, urllib.request
M = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'models'); os.makedirs(M, exist_ok=True)
def get(url):
    print('downloading', url); return urllib.request.urlopen(url).read()
if not os.path.exists(os.path.join(M, 'yunet.onnx')):
    open(os.path.join(M, 'yunet.onnx'), 'wb').write(get('https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx'))
if not os.path.exists(os.path.join(M, 'scrfd_10g.onnx')):
    z = zipfile.ZipFile(io.BytesIO(get('https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip')))
    open(os.path.join(M, 'scrfd_10g.onnx'), 'wb').write(z.read([n for n in z.namelist() if n.endswith('det_10g.onnx')][0]))
print('ok:', os.listdir(M))
