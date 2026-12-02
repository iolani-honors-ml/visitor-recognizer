"""Tests for the scaffold itself (not for students). Run: python -m pytest -q"""
import math

import numpy as np
import pytest

from vr import reference, score
from vr.checks import _toy, check_decide
from vr.contracts import OTHER, make_decide
from vr.data import Dataset, Split


def _split(features, labels, extra_slices=None):
    n = len(labels)
    slices = {"turned": np.zeros(n, bool), **(extra_slices or {})}
    return Split(np.asarray(features, np.float32), np.array(labels, dtype=object), slices,
                 np.array([f"img_{i}" for i in range(n)], dtype=object),
                 np.zeros((n, 4), np.float32), np.zeros((n, 5, 2), np.float32))


def _toy_dataset():
    personas, background = _toy(n_people=3, k=10, seed=1)
    rng = np.random.default_rng(2)
    guide_rows = [p.embeddings[i] for p in personas for i in range(3)]
    guide_labels = [p.name for p in personas for _ in range(3)]
    strangers = rng.normal(size=(60, 512))
    strangers /= np.linalg.norm(strangers, axis=1, keepdims=True)
    dev = _split(np.vstack([guide_rows, strangers[:30]]), guide_labels + [OTHER] * 30)
    cal = _split(strangers[30:], [OTHER] * 30)
    return Dataset("toy", personas, background, {"dev": dev, "calibration": cal})


def test_threshold_allows_at_most_the_rate():
    guesses = [("A", c) for c in np.linspace(0.1, 0.9, 100)]
    t = score.set_threshold(guesses, rate=0.05)
    named = sum(c >= t for _, c in guesses)
    assert named <= 5 and named >= 4


def test_threshold_ignores_other_guesses():
    guesses = [(OTHER, 0.99)] * 10 + [("A", 0.2)]
    assert score.set_threshold(guesses, rate=0.0) > 0.2


def test_threshold_all_other():
    assert score.set_threshold([(OTHER, 0.5)] * 5, rate=0.0) == 0.0


def test_make_decide_applies_threshold():
    d = make_decide(lambda m, f: ("A", f), None, 0.5)
    assert d(0.6) == ("A", 0.6)
    assert d(0.4) == (OTHER, 0.4)


def test_reference_passes_checks(capsys):
    assert check_decide(reference.enroll, reference.guess)
    assert "All checks passed" in capsys.readouterr().out


def test_checks_catch_a_bad_guess(capsys):
    assert not check_decide(reference.enroll, lambda m, f: "Serena")
    assert "❌" in capsys.readouterr().out


def test_scorecard_on_toy_data():
    data = _toy_dataset()
    card = score.evaluate(reference.enroll, reference.guess, data)
    assert card.score == 1.0  # toy Guides are easy
    assert card.wrong_name_rate <= 0.1
    rows = {r["slice"]: r for r in card.rows()}
    assert rows["all"]["guides"] == 9 and rows["all"]["others"] == 30


def test_missed_detection_counts_as_not_recognized():
    data = _toy_dataset()
    data.splits["dev"].features[0] = np.nan
    card = score.evaluate(reference.enroll, reference.guess, data)
    assert card.not_detected[0] and not card.right[0]
    assert math.isclose(card.score, 8 / 9)
    assert card.failures("all", "missed")[0]["answer"] == "(no face found)"
