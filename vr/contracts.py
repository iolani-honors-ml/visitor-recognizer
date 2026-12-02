"""Stage contracts, v0: what each Stage takes in and gives back.

v0 checks only shapes, types and the basic rules. Contract v1 adds the
class's merged test conditions.

    Detect : RGB image (H x W x 3, uint8)       -> list[Face]
    Embed  : face crops (N x 3 x 160 x 160)     -> features (N x 512), length 1 each
    Enroll : list[Persona] + background (M x 512) -> model (anything you like)
    Decide : model + features (512,)            -> (name or "Other", confidence 0..1)

Students write Enroll and a *guess* function. The scaffold turns a guess into
a Decide by applying the threshold (see vr.score.set_threshold), so every Fork
sets its threshold the same way.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

CONTRACT_VERSION = "v0"
EMBED_DIM = 512
CROP_SIZE = 160
OTHER = "Other"


@dataclass
class Face:
    """One face found by Detect."""

    box: np.ndarray  # (4,) x1, y1, x2, y2 in pixels
    score: float  # detector confidence, 0..1
    landmarks: np.ndarray  # (5, 2) left eye, right eye, nose, mouth left, mouth right
    crop: "object"  # torch.Tensor (3, 160, 160), standardized the way Embed expects


@dataclass
class Persona:
    """The stored record of one person: a name and their face features."""

    name: str
    embeddings: np.ndarray  # (k, 512) float32, one row per frame
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.embeddings = np.asarray(self.embeddings, dtype=np.float32)


def make_decide(guess_fn, model, threshold):
    """Turn a student's guess function into a full Decide stage.

    guess_fn(model, features) -> (name, confidence). If the confidence is below
    the threshold, the answer is Other: the system must not guess.
    """

    def decide(features):
        name, conf = guess_fn(model, features)
        if name == OTHER or conf < threshold:
            return OTHER, float(conf)
        return name, float(conf)

    return decide
