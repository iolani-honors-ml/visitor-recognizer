"""Contract v0 check cells. Each check prints one line in plain English.

    from vr.checks import check_decide
    check_decide(my_enroll, my_guess)

Returns True only if every check passes.
"""
from __future__ import annotations

import time

import numpy as np

from .contracts import CROP_SIZE, EMBED_DIM, OTHER, Persona

ENROLL_SECONDS = 10.0


class _Report:
    def __init__(self, title):
        self.title, self.ok = title, True
        print(f"{title} - contract v0")

    def check(self, passed, good, bad):
        self.ok &= bool(passed)
        print(("  ✅ " + good) if passed else ("  ❌ " + bad))
        return passed

    def done(self):
        print("  All checks passed." if self.ok else "  Some checks failed; fix the ❌ lines first.")
        return self.ok


def _toy(n_people=4, k=20, seed=0):
    """Small made-up data: each person is a cluster of points on the 512-d sphere."""
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(n_people + 30, EMBED_DIM))

    def cloud(c, n):
        x = c + 0.6 * rng.normal(size=(n, EMBED_DIM))
        return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)

    personas = [Persona(f"Person {i + 1}", cloud(centers[i], k)) for i in range(n_people)]
    background = np.concatenate([cloud(c, 2) for c in centers[n_people:]])
    return personas, background


def _try(fn, *args):
    try:
        return fn(*args), None
    except Exception as e:  # report, don't crash the notebook
        return None, f"{type(e).__name__}: {e}"


def check_decide(enroll_fn, guess_fn, data=None):
    """Check a student's Enroll + guess against contract v0.

    data: optional vr.data.Dataset; if given, the timing check uses the real Guides.
    """
    r = _Report("Decide check")
    personas, background = (data.personas, data.background) if data else _toy()
    names = {p.name for p in personas}

    t0 = time.perf_counter()
    model, err = _try(enroll_fn, personas, background)
    secs = time.perf_counter() - t0
    if not r.check(err is None, "enroll runs on the Personas and background.",
                   f"enroll crashed: {err}"):
        return r.done()
    r.check(secs <= ENROLL_SECONDS, f"enroll finished in {secs:.1f} s (limit {ENROLL_SECONDS:.0f} s).",
            f"enroll took {secs:.1f} s; the limit is {ENROLL_SECONDS:.0f} s, so a new visitor would wait too long.")

    one, err = _try(enroll_fn, personas[:1], background)
    r.check(err is None, "enroll works with only one Persona.",
            f"enroll crashed with only one Persona ({err}). The first visitor to opt in would break it.")

    x = personas[0].embeddings[0].copy()
    out, err = _try(guess_fn, model, x)
    if not r.check(err is None, "guess runs on one face's features.", f"guess crashed: {err}"):
        return r.done()
    shape_ok = isinstance(out, tuple) and len(out) == 2
    if not r.check(shape_ok, "guess returns a pair: (name, confidence).",
                   f"guess must return (name, confidence); it returned {out!r}."):
        return r.done()
    name, conf = out
    r.check(name in names or name == OTHER, f"the name '{name}' is a Persona's name or '{OTHER}'.",
            f"the name {name!r} is neither a Persona's name nor '{OTHER}'.")
    is_num = isinstance(conf, (int, float, np.floating)) and not isinstance(conf, bool)
    r.check(is_num and 0.0 <= float(conf) <= 1.0, f"confidence {float(conf) if is_num else conf} is a number from 0 to 1.",
            f"confidence must be a number from 0 to 1; got {conf!r}.")

    r.check(np.array_equal(x, personas[0].embeddings[0]), "guess leaves the input features unchanged.",
            "guess changed the features it was given. Copy them before modifying.")
    again, _ = _try(guess_fn, model, x)
    r.check(again == out, "guess gives the same answer twice for the same face.",
            f"guess answered {out!r}, then {again!r} for the same face. Answers must be repeatable.")

    hits = 0
    for p in personas:
        g, e = _try(guess_fn, model, p.embeddings[0])
        hits += (e is None and g and g[0] == p.name)
    r.check(hits >= 0.75 * len(personas),
            f"{hits} of {len(personas)} Personas are recognized from one of their own enrollment frames.",
            f"only {hits} of {len(personas)} Personas are recognized from their own enrollment frames. "
            "Something is wrong before thresholds even matter.")
    return r.done()


def check_detect(detect_fn, image):
    """Check a Detect stage on one RGB image that contains a face."""
    r = _Report("Detect check")
    faces, err = _try(detect_fn, image)
    if not r.check(err is None and isinstance(faces, list), "detect returns a list of faces.",
                   f"detect must return a list; got {err or type(faces).__name__}."):
        return r.done()
    if not r.check(len(faces) >= 1, f"detect found {len(faces)} face(s).", "detect found no face in an image that has one."):
        return r.done()
    f = faces[0]
    r.check(np.asarray(f.box).shape == (4,), "each face has a box (x1, y1, x2, y2).", "a face's box must have 4 numbers.")
    r.check(np.asarray(f.landmarks).shape == (5, 2), "each face has 5 landmarks.", "a face's landmarks must be 5 (x, y) points.")
    r.check(tuple(f.crop.shape) == (3, CROP_SIZE, CROP_SIZE), f"each crop is 3 x {CROP_SIZE} x {CROP_SIZE}.",
            f"crop shape is {tuple(f.crop.shape)}; Embed needs 3 x {CROP_SIZE} x {CROP_SIZE}.")
    return r.done()


def check_embed(embed_fn, crops):
    """Check an Embed stage on a batch of crops (N x 3 x 160 x 160)."""
    r = _Report("Embed check")
    out, err = _try(embed_fn, crops)
    if not r.check(err is None, "embed runs on a batch of crops.", f"embed crashed: {err}"):
        return r.done()
    out = np.asarray(out)
    r.check(out.shape == (len(crops), EMBED_DIM), f"embed returns {EMBED_DIM} numbers per face.",
            f"embed returned shape {out.shape}; expected ({len(crops)}, {EMBED_DIM}).")
    norms = np.linalg.norm(out, axis=1)
    r.check(np.allclose(norms, 1, atol=1e-3), "every feature list has length 1 (points on a sphere).",
            "feature lists must have length 1; normalize them.")
    return r.done()
