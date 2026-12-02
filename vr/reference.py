"""The reference Enroll and guess: nearest average face.

Deliberately simple. It proves the contract can be passed, and every Fork
must beat its score. It needs no training at all: enrolling a new Persona is
just one average.
"""
from __future__ import annotations

import numpy as np

from .contracts import OTHER


def _unit(x):
    x = np.asarray(x, dtype=np.float32)
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(1e-12)


def enroll(personas, background):
    """Average each Persona's features. The background is not used."""
    names = [p.name for p in personas]
    centers = np.stack([_unit(_unit(p.embeddings).mean(axis=0)) for p in personas])
    return {"names": names, "centers": centers}


def guess(model, features):
    """Name of the nearest average face, and how close it is (0..1)."""
    if not model["names"]:
        return OTHER, 0.0
    sims = model["centers"] @ _unit(features)  # cosine similarity, -1..1
    i = int(np.argmax(sims))
    return model["names"][i], float((sims[i] + 1) / 2)
