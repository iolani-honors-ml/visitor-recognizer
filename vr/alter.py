"""Camera-condition alterations for the test sets: distance, blur, occlusion.

LFW photos are clean news shots; the mirror's camera won't be. These simulate
what it will see. The hidden set uses DIFFERENT strengths than dev, so a Fork
that trains on exactly dev's alterations gains nothing unless it generalizes.

Occlusions are placed from the face's box and landmarks, measured on the
unaltered photo.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ALTERATIONS = ("far", "blur", "sunglasses", "mask")

STRENGTH = {
    "dev": {"far_px": 40, "blur_radius": 3.0, "glasses_half_height": 0.11, "mask_color": (170, 190, 210)},
    "hidden": {"far_px": 32, "blur_radius": 4.0, "glasses_half_height": 0.14, "mask_color": (235, 235, 235)},
}


def apply(img, kind, box, landmarks, split="dev"):
    """Return an altered copy of an RGB uint8 image (H x W x 3)."""
    s = STRENGTH[split]
    h, w = img.shape[:2]
    im = Image.fromarray(np.asarray(img, dtype=np.uint8))
    if kind == "far":
        # the face shrinks to about far_px pixels tall, then is shown at full size again
        face_h = max(box[3] - box[1], 1)
        scale = s["far_px"] / face_h
        small = im.resize((max(int(w * scale), 8), max(int(h * scale), 8)), Image.BILINEAR)
        return np.asarray(small.resize((w, h), Image.BILINEAR))
    if kind == "blur":
        return np.asarray(im.filter(ImageFilter.GaussianBlur(s["blur_radius"] * w / 250)))
    x1, y1, x2, y2 = box
    fw = x2 - x1
    lm = np.asarray(landmarks)
    dr = ImageDraw.Draw(im)
    if kind == "sunglasses":
        ey = lm[:2, 1].mean()
        hh = s["glasses_half_height"] * fw
        dr.rectangle([x1 + 0.05 * fw, ey - hh, x2 - 0.05 * fw, ey + hh * 0.9], fill=(20, 20, 20))
    elif kind == "mask":
        dr.rectangle([x1, lm[2, 1] - 0.02 * fw, x2, y2 + 0.05 * fw], fill=s["mask_color"])
    else:
        raise ValueError(f"unknown alteration {kind!r}")
    return np.asarray(im)
