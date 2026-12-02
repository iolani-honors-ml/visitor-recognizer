# Visitor recognizer: class scaffold (contract v0)

Honors Machine Learning, unit U04. A face-recognition pipeline built from
Stages that each follow a fixed contract:

```
photo → Detect → Embed → Decide → name or "Other"
         given    given    yours
```

Detect and Embed are borrowed, pretrained networks. You write **Enroll** (learn
the Guides from their face features) and a **guess** function (who is this,
and how sure are you?). The scaffold applies the threshold, so the system
answers "Other" instead of guessing.

The data are precomputed face features from LFW (Labeled Faces in the Wild):
8 pretend Guides and about 2,000 strangers who were never seen in training.

## Start in Colab

```python
!git -c advice.detachedHead=false clone -q --depth 1 --branch v0 https://github.com/iolani-honors-ml/visitor-recognizer
import sys; sys.path.insert(0, "visitor-recognizer")

from vr import data, reference, score
from vr.checks import check_decide
from vr.gallery import show_failures

d = data.load("A")                       # Guides, strangers, calibration and dev splits
check_decide(reference.enroll, reference.guess, d)
card = score.evaluate(reference.enroll, reference.guess, d)
card                                     # the scorecard, one row per slice
show_failures(card, d, card.worst_slice())
```

Running Detect and Embed yourself (on new photos) needs one extra install:

```python
!pip install -q --no-deps facenet-pytorch==2.6.0
from vr.pipeline import make_pipeline
pipe = make_pipeline()                   # combination A: MTCNN + facenet (VGGFace2)
```

## Your Decide stage

```python
def my_enroll(personas, background):
    # personas: list of Persona(name, embeddings (k x 512))
    # background: (m x 512) features of strangers, the "Other" examples
    ...
    return model                         # anything you like

def my_guess(model, features):
    # features: (512,) one face
    ...
    return name, confidence              # a Persona's name (or "Other"), and 0..1

check_decide(my_enroll, my_guess, d)     # contract v0: every line must be ✅
score.evaluate(my_enroll, my_guess, d)   # beat the reference
```

## The score

The threshold is set on the **calibration** strangers so at most 1% of them get
a Guide's name. With that threshold, the score is the share of dev Guide photos
named correctly. The scorecard also shows how many **dev** strangers got a name;
the threshold never saw them, so that number is an honest check.

Slices: `plain` (unaltered photos); natural slices sorted from Detect's output
(`turned`, `dim`, `small face`, `several faces`); and camera conditions
(`far`, `blur`, `sunglasses`, `mask`). The teacher's hidden set uses different
strengths of the camera conditions.

## Versions

Notebooks clone a fixed tag (`--branch v0`), so an assignment never changes
under you. Contract v1, with the class's merged test conditions, will be tag `v1`.

## For the teacher

- Rebuild the data (once, about 40 minutes on a laptop):
  `python scripts/build_data.py --combination A --hidden-out ~/vr-hidden --thumbnails`.
  The hidden split goes only to `--hidden-out`; never commit it.
- Score a Fork on the hidden set:
  `d = data.load("A", hidden_folder="~/vr-hidden")`, then
  `score.evaluate(enroll, guess, d, "hidden", threshold=dev_card.threshold)`.
- Tests for the scaffold: `python -m pytest -q`.
- Combinations B, C and D (for the comparison in the sprint): rebuild with `--combination B` etc.

LFW: Huang et al., *Labeled Faces in the Wild*, University of Massachusetts Amherst, 2007.
Face models: `facenet-pytorch` (Tim Esler), MTCNN (Zhang et al., 2016),
Inception-ResNet facenet weights trained on VGGFace2 and CASIA-WebFace.
