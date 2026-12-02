"""Failure gallery: look at the faces your model got wrong.

    from vr.gallery import show_failures
    show_failures(card, data, "far")             # Guides not named, in the far slice
    show_failures(card, data, "all", "wrong name")  # strangers who got a Guide's name

Shows each photo as the model saw it (altered photos are re-made from the
plain thumbnail), with the truth, the answer and the confidence.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import alter
from .data import HERE

THUMB_DIR = HERE / "dev_images"
LFW_SIZE = 250


def photo(split, row, split_name="dev", folder=THUMB_DIR):
    """The photo for one row, altered the same way the model saw it."""
    from PIL import Image

    iid = split.image_ids[row]
    base, _, kind = iid.partition("#")
    path = Path(folder) / f"{base}.jpg"
    if not path.exists():
        return None
    img = np.asarray(Image.open(path).convert("RGB"))
    if not kind:
        return img
    k = img.shape[0] / LFW_SIZE
    # occlusions are placed from the plain photo's box/landmarks; find that row
    plain = np.flatnonzero(split.image_ids == base)
    src = plain[0] if len(plain) else row
    return alter.apply(img, kind, split.boxes[src] * k, split.landmarks[src] * k, split_name)


def show_failures(card, data, slice_name="all", kind="missed", n=12, cols=6):
    import matplotlib.pyplot as plt

    fails = card.failures(slice_name, kind)
    if not fails:
        print(f"No '{kind}' failures in slice '{slice_name}'.")
        return
    shown = fails[:n]
    rows = (len(shown) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(2.1 * cols, 2.6 * rows), squeeze=False)
    split = data.splits[card.split]
    for ax in axes.flat:
        ax.axis("off")
    for ax, f in zip(axes.flat, shown):
        img = photo(split, f["row"], card.split)
        if img is not None:
            ax.imshow(img)
        ax.set_title(f"truth: {f['truth']}\nsaid: {f['answer']}\nconf {f['confidence']}", fontsize=7)
    fig.suptitle(f"{kind} - slice '{slice_name}' ({len(fails)} total, showing {len(shown)})", fontsize=10)
    plt.tight_layout()
    plt.show()
