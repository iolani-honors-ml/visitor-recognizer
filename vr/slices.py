"""Sort images into Slices automatically, from what Detect reports.

Each measurement comes from the face Detect chose (the one nearest the image
centre, which in LFW is the named person):
    turned        how far the nose sits from the middle of the eyes (head turned)
    dim           average brightness of the face crop
    small face    face box height as a share of the image height (distance)
    several faces more than one face found in the image
Haircut, clothes and expression can't be measured this way; they come later
from real Personas.
"""
from __future__ import annotations

import numpy as np

SLICE_SHARE = 0.2  # turned / dim / small face = the most extreme 20% of dev images


def measure(img, faces, chosen):
    """Measurements for one image. faces: all Faces found; chosen: the one we keep."""
    lm = np.asarray(chosen.landmarks, dtype=float)
    eyes = lm[:2][np.argsort(lm[:2, 0])]  # left-to-right in the image
    eye_mid = eyes.mean(axis=0)
    eye_dist = max(float(np.linalg.norm(eyes[1] - eyes[0])), 1e-6)
    yaw = float((lm[2, 0] - eye_mid[0]) / eye_dist)
    x1, y1, x2, y2 = chosen.box
    crop = np.asarray(chosen.crop) * 128.0 + 127.5
    return {
        "yaw": yaw,
        "brightness": float(crop.mean()),
        "face_height": float((y2 - y1) / img.shape[0]),
        "n_faces": int(len(faces)),
    }


def pick_central(img, faces):
    """The face whose box centre is nearest the image centre."""
    h, w = img.shape[:2]
    c = np.array([w / 2, h / 2])
    d = [np.linalg.norm(np.array([(f.box[0] + f.box[2]) / 2, (f.box[1] + f.box[3]) / 2]) - c) for f in faces]
    return faces[int(np.argmin(d))]


def cutoffs(measurements, share=SLICE_SHARE):
    """Numeric cut-offs, fixed once from the dev images and reused everywhere."""
    yaw = np.abs([m["yaw"] for m in measurements])
    bright = np.array([m["brightness"] for m in measurements])
    height = np.array([m["face_height"] for m in measurements])
    return {
        "turned_abs_yaw_min": float(np.quantile(yaw, 1 - share)),
        "dim_brightness_max": float(np.quantile(bright, share)),
        "small_face_height_max": float(np.quantile(height, share)),
    }


def assign(m, cut):
    return {
        "turned": abs(m["yaw"]) >= cut["turned_abs_yaw_min"],
        "dim": m["brightness"] <= cut["dim_brightness_max"],
        "small face": m["face_height"] <= cut["small_face_height_max"],
        "several faces": m["n_faces"] > 1,
    }
