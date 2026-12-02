"""Precomputed face features for the prototype (LFW, combination A by default).

Layout of a data folder (one per face-model combination, e.g. data/A):
    personas.npz     the pretend Guides' enrollment features (20 per Guide)
    background.npz   LFW strangers for training: the permanent background Other
    calibration.npz  different strangers, used only to set the threshold
    dev.npz          dev split: features, labels, slices, image ids, plus
                     altered copies (far, blur, sunglasses, mask)
The hidden split is never in the repository; the teacher keeps it locally.
A row whose features are all NaN is a face Detect failed to find.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .contracts import Persona

HERE = Path(__file__).resolve().parent.parent / "data"


@dataclass
class Split:
    features: np.ndarray  # (n, 512); NaN row = Detect missed the face
    labels: np.ndarray  # (n,) object: Guide name or "Other"
    slices: dict  # slice name -> (n,) bool
    image_ids: np.ndarray  # (n,) e.g. "Serena_Williams_0004" or "Serena_Williams_0004#far"
    boxes: np.ndarray  # (n, 4) face box in the 250 x 250 photo
    landmarks: np.ndarray  # (n, 5, 2)

    @property
    def detected(self):
        return ~np.isnan(self.features).any(axis=1)


@dataclass
class Dataset:
    combination: str
    personas: list
    background: np.ndarray
    splits: dict


def _load_split(path):
    z = np.load(path, allow_pickle=False)
    slices = {k[len("slice_"):]: z[k].astype(bool) for k in z.files if k.startswith("slice_")}
    return Split(
        features=z["features"].astype(np.float32),
        labels=z["labels"].astype(object),
        slices=slices,
        image_ids=z["image_ids"].astype(object),
        boxes=z["boxes"],
        landmarks=z["landmarks"],
    )


def load(combination="A", folder=None, hidden_folder=None):
    """Load the Guides, background, calibration and dev splits (and hidden, if you have it)."""
    root = Path(folder) if folder else HERE / combination
    p = np.load(root / "personas.npz", allow_pickle=False)
    personas = [
        Persona(name=str(n), embeddings=p["embeddings"][p["owner"] == i])
        for i, n in enumerate(p["names"])
    ]
    background = np.load(root / "background.npz")["features"].astype(np.float32)
    splits = {"calibration": _load_split(root / "calibration.npz"), "dev": _load_split(root / "dev.npz")}
    if hidden_folder:
        splits["hidden"] = _load_split(Path(hidden_folder).expanduser() / combination / "hidden.npz")
    return Dataset(combination, personas, background, splits)
