"""Detect and Embed, ready-made. Pick a combination with one setting:

    pipe = make_pipeline(detect="mtcnn", embed="facenet-vggface2")   # A, the default
    faces = pipe.detect(rgb_image)          # list[Face]
    feats = pipe.embed([f.crop for f in faces])   # (N, 512)

Combinations: A mtcnn + facenet-vggface2, B yunet + facenet-vggface2,
C mtcnn + facenet-casia, D yunet + facenet-casia.

Both detectors crop the same way (box plus margin, resized to 160 x 160,
standardized as (pixel - 127.5) / 128), which is what facenet was trained on.
"""
from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np

from .contracts import CROP_SIZE, Face

COMBINATIONS = {
    "A": ("mtcnn", "facenet-vggface2"),
    "B": ("yunet", "facenet-vggface2"),
    "C": ("mtcnn", "facenet-casia"),
    "D": ("yunet", "facenet-casia"),
}
MARGIN = 0
YUNET_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
    "face_detection_yunet_2023mar.onnx"
)
CACHE = Path.home() / ".cache" / "visitor-recognizer"


def _device():
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def _standardize_crop(img, box, margin=MARGIN):
    """Crop box (+margin) from an RGB uint8 image, resize to 160, standardize."""
    import torch
    from PIL import Image

    h, w = img.shape[:2]
    x1, y1, x2, y2 = box
    mx = margin * (x2 - x1) / (CROP_SIZE - margin) if margin else 0
    my = margin * (y2 - y1) / (CROP_SIZE - margin) if margin else 0
    x1, y1 = int(max(x1 - mx / 2, 0)), int(max(y1 - my / 2, 0))
    x2, y2 = int(min(x2 + mx / 2, w)), int(min(y2 + my / 2, h))
    face = Image.fromarray(img[y1:y2, x1:x2]).resize((CROP_SIZE, CROP_SIZE), Image.BILINEAR)
    t = torch.from_numpy(np.asarray(face, dtype=np.float32)).permute(2, 0, 1)
    return (t - 127.5) / 128.0


class _MTCNN:
    def __init__(self):
        from facenet_pytorch import MTCNN

        self.m = MTCNN(image_size=CROP_SIZE, margin=MARGIN, keep_all=True, post_process=True, device=_device())

    def __call__(self, img):
        from PIL import Image

        pil = Image.fromarray(np.asarray(img, dtype=np.uint8))
        boxes, probs, lms = self.m.detect(pil, landmarks=True)
        if boxes is None:
            return []
        return [
            Face(box=b.astype(np.float32), score=float(p), landmarks=l.astype(np.float32),
                 crop=_standardize_crop(np.asarray(img), b))
            for b, p, l in zip(boxes, probs, lms)
        ]


class _YuNet:
    def __init__(self, score_threshold=0.7):
        import cv2

        path = CACHE / Path(YUNET_URL).name
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(YUNET_URL, path)
        self.m = cv2.FaceDetectorYN.create(str(path), "", (320, 320), score_threshold)

    def __call__(self, img):
        import cv2

        img = np.asarray(img, dtype=np.uint8)
        h, w = img.shape[:2]
        self.m.setInputSize((w, h))
        _, out = self.m.detect(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        if out is None:
            return []
        faces = []
        for row in out:
            x, y, bw, bh = row[:4]
            box = np.array([x, y, x + bw, y + bh], dtype=np.float32)
            # YuNet landmark order: right eye, left eye, nose, mouth right, mouth left (image left/right)
            lm = row[4:14].reshape(5, 2).astype(np.float32)
            faces.append(Face(box=box, score=float(row[14]), landmarks=lm, crop=_standardize_crop(img, box)))
        return faces


class _Facenet:
    def __init__(self, weights):
        from facenet_pytorch import InceptionResnetV1

        self.dev = _device()
        self.m = InceptionResnetV1(pretrained=weights).eval().to(self.dev)

    def __call__(self, crops):
        import torch

        if len(crops) == 0:
            return np.zeros((0, 512), dtype=np.float32)
        batch = torch.stack(list(crops)) if not torch.is_tensor(crops) else crops
        with torch.inference_mode():
            out = self.m(batch.to(self.dev)).cpu().numpy()
        return out / np.linalg.norm(out, axis=1, keepdims=True)


class Pipeline:
    def __init__(self, detect="mtcnn", embed="facenet-vggface2"):
        self.detect_name, self.embed_name = detect, embed
        self.detect = {"mtcnn": _MTCNN, "yunet": _YuNet}[detect]()
        weights = {"facenet-vggface2": "vggface2", "facenet-casia": "casia-webface"}[embed]
        self.embed = _Facenet(weights)

    def __repr__(self):
        return f"Pipeline(detect={self.detect_name!r}, embed={self.embed_name!r})"


def make_pipeline(detect="mtcnn", embed="facenet-vggface2", combination=None):
    """Build Detect + Embed. Pass combination='B' (etc.) as a shortcut."""
    if combination:
        detect, embed = COMBINATIONS[combination]
    return Pipeline(detect, embed)
