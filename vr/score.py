"""The score: recognition rate at a fixed wrong-name rate, overall and by Slice.

Wrong name = a stranger (Other) is given a Guide's name. It is the worst
mistake, so the threshold is set on the CALIBRATION strangers to name at most
WRONG_NAME_RATE of them. Then, on dev (different strangers), we ask: how many
Guides are named correctly, and how many strangers got a name anyway?

A face Detect failed to find counts as "not recognized" for a Guide.
"""
from __future__ import annotations

import math
import time

import numpy as np

from .alter import ALTERATIONS
from .contracts import OTHER, make_decide

WRONG_NAME_RATE = 0.01


def _named_conf(guesses):
    """Confidence of each guess, or -inf when the guess was Other."""
    return np.array([c if n != OTHER else -math.inf for n, c in guesses], dtype=float)


def set_threshold(other_guesses, rate=WRONG_NAME_RATE):
    """Lowest threshold that names at most `rate` of these strangers."""
    conf = np.sort(_named_conf(other_guesses))[::-1]
    allowed = int(math.floor(rate * len(conf)))
    if allowed >= len(conf):
        return 0.0
    edge = conf[allowed]  # the first stranger we must refuse
    if edge == -math.inf:
        return 0.0
    return float(np.nextafter(edge, math.inf))


def _guess_all(guess_fn, model, split):
    det = split.detected
    return [guess_fn(model, f) if ok else (OTHER, 0.0) for f, ok in zip(split.features, det)]


def _rate(mask):
    n = int(mask.size)
    return (float(mask.mean()) if n else float("nan")), n


def evaluate(enroll_fn, guess_fn, data, split="dev", threshold=None, rate=WRONG_NAME_RATE):
    """Train with enroll_fn, set the threshold on calibration, score the split.

    data: a vr.data.Dataset. Pass threshold= to reuse one (e.g. dev's, on hidden).
    Returns a Scorecard.
    """
    t0 = time.perf_counter()
    model = enroll_fn(data.personas, data.background)
    enroll_s = time.perf_counter() - t0

    if threshold is None:
        cal = data.splits["calibration"]
        threshold = set_threshold(_guess_all(guess_fn, model, cal), rate)

    s = data.splits[split]
    guesses = _guess_all(guess_fn, model, s)
    is_guide = s.labels != OTHER
    decide = make_decide(lambda _m, g: g, None, threshold)
    answers = np.array([decide(g)[0] for g in guesses], dtype=object)

    altered = np.zeros(len(s.labels), bool)
    for k in ALTERATIONS:
        altered |= s.slices.get(k, np.zeros_like(altered))
    return Scorecard(
        split=split,
        threshold=threshold,
        enroll_seconds=enroll_s,
        labels=s.labels,
        answers=answers,
        confidences=np.array([c for _, c in guesses], dtype=float),
        right=(answers == s.labels) & is_guide,
        wrong_name=(answers != OTHER) & ~is_guide,
        mixed_up=(answers != OTHER) & (answers != s.labels) & is_guide,
        not_detected=~s.detected,
        is_guide=is_guide,
        slices={"plain": ~altered, **s.slices},
        image_ids=s.image_ids,
    )


ROW_ORDER = ["plain", "turned", "dim", "small face", "several faces", *ALTERATIONS]


class Scorecard:
    def __init__(self, **kw):
        self.__dict__.update(kw)

    @property
    def score(self):
        """Share of Guide photos named correctly (all rows, plain and altered)."""
        return _rate(self.right[self.is_guide])[0]

    @property
    def wrong_name_rate(self):
        return _rate(self.wrong_name[~self.is_guide])[0]

    def rows(self):
        out = []
        names = ["all"] + [n for n in ROW_ORDER if n in self.slices]
        for name in names:
            m = np.ones_like(self.is_guide) if name == "all" else self.slices[name]
            rec, n_g = _rate(self.right[m & self.is_guide])
            out.append({
                "slice": name,
                "guides": n_g,
                "recognized": rec,
                "mixed up": _rate(self.mixed_up[m & self.is_guide])[0],
                "not detected": _rate(self.not_detected[m & self.is_guide])[0],
                "others": int((m & ~self.is_guide).sum()),
                "wrong name": _rate(self.wrong_name[m & ~self.is_guide])[0],
            })
        return out

    def table(self):
        """The scorecard as a pandas DataFrame (one row per Slice)."""
        import pandas as pd

        return pd.DataFrame(self.rows()).set_index("slice")

    def worst_slice(self):
        rows = [r for r in self.rows() if r["slice"] not in ("all", "plain") and r["guides"]]
        return min(rows, key=lambda r: r["recognized"])["slice"]

    def failures(self, slice_name="all", kind="missed"):
        """Failures in a slice. kind: 'missed' (Guide not named), 'mixed up', 'wrong name'."""
        m = np.ones_like(self.is_guide) if slice_name == "all" else self.slices[slice_name]
        which = {
            "missed": self.is_guide & ~self.right,
            "mixed up": self.mixed_up,
            "wrong name": self.wrong_name,
        }[kind]
        return [
            {
                "row": int(i),
                "image_id": self.image_ids[i],
                "truth": self.labels[i],
                "answer": self.answers[i] if not self.not_detected[i] else "(no face found)",
                "confidence": round(float(self.confidences[i]), 3),
            }
            for i in np.flatnonzero(m & which)
        ]

    def __repr__(self):
        lines = [
            f"Scorecard ({self.split}) - contract v0",
            f"  score: {self.score:.1%} of Guide photos named correctly",
            f"  threshold {self.threshold:.3f}, set so at most {WRONG_NAME_RATE:.0%} of calibration strangers get a name;"
            f" on {self.split} strangers it named {self.wrong_name_rate:.1%}",
            f"  enroll took {self.enroll_seconds:.2f} s",
            "",
            f"  {'slice':<15}{'guides':>7}{'recognized':>12}{'mixed up':>10}{'no face':>9}{'others':>8}{'wrong name':>12}",
        ]
        for r in self.rows():
            lines.append(
                f"  {r['slice']:<15}{r['guides']:>7}{_pct(r['recognized']):>12}{_pct(r['mixed up']):>10}"
                f"{_pct(r['not detected']):>9}{r['others']:>8}{_pct(r['wrong name']):>12}"
            )
        return "\n".join(lines)


def _pct(x):
    return "-" if x != x else f"{x:.0%}"
