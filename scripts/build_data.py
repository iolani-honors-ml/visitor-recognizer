"""Teacher-only: build the precomputed features from LFW.

    python scripts/build_data.py --combination A --hidden-out ~/vr-hidden --thumbnails

Writes data/<combination>/{personas,background,calibration,dev}.npz and
manifest.json, plus data/dev_images/ (plain thumbnails for the failure
gallery; altered versions are made on the fly). The hidden split goes ONLY to
--hidden-out, never into the repository.

Splits:
    personas     8 Guides x 20 photos (enrollment)
    background   LFW strangers for training (permanent background Other)
    calibration  different strangers, used only to set the threshold
    dev          Guides' dev photos + new strangers, plus altered copies
    hidden       teacher only: Guides' hidden photos + new strangers, altered
                 at different strengths
Slice membership (turned, dim, small face, several faces) is decided once on
combination A's Detect output and reused, so every combination is sliced on
the same photos.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from vr import alter as AL  # noqa: E402
from vr import slices as S  # noqa: E402
from vr.contracts import OTHER  # noqa: E402
from vr.pipeline import COMBINATIONS, make_pipeline  # noqa: E402

SEED = 2627
GUIDES = [  # 4 women, 4 men; all have 40+ photos in LFW
    "Serena Williams", "Laura Bush", "Jennifer Capriati", "Gloria Macapagal Arroyo",
    "Colin Powell", "Junichiro Koizumi", "Luiz Inacio Lula da Silva", "Hugo Chavez",
]
PER_GUIDE = {"train": 20, "dev": 10, "hidden": 10}
OTHER_PEOPLE = {"background": 500, "calibration": 500, "dev": 500, "hidden": 500}
PER_OTHER = 2
ALTERED_OTHERS = 150  # strangers per split that also get altered copies
NATURAL = ["turned", "dim", "small face", "several faces"]
THUMB = 112


def load_lfw(data_home):
    from sklearn.datasets import fetch_lfw_people

    lfw = fetch_lfw_people(min_faces_per_person=0, resize=1.0, color=True, slice_=None, data_home=data_home)
    imgs = (lfw.images * 255).clip(0, 255).astype(np.uint8) if lfw.images.max() <= 1.0 else lfw.images.astype(np.uint8)
    names = lfw.target_names
    seen, ids = {}, []
    for t in lfw.target:
        k = seen.get(t, 0) + 1
        seen[t] = k
        ids.append(f"{names[t].replace(' ', '_')}_{k:04d}")
    return imgs, lfw.target, names, np.array(ids)


def choose(target, names, rng):
    by_person = {i: np.flatnonzero(target == i) for i in range(len(names))}
    name_to_i = {n: i for i, n in enumerate(names)}
    plan = {k: [] for k in ("train", "background", "calibration", "dev", "hidden")}
    for g in GUIDES:
        idx = rng.permutation(by_person[name_to_i[g]])
        a, b, c = PER_GUIDE["train"], PER_GUIDE["dev"], PER_GUIDE["hidden"]
        plan["train"] += [(i, g) for i in idx[:a]]
        plan["dev"] += [(i, g) for i in idx[a:a + b]]
        plan["hidden"] += [(i, g) for i in idx[a + b:a + b + c]]
    others = rng.permutation([i for n, i in name_to_i.items() if n not in GUIDES])
    start = 0
    for split, n in OTHER_PEOPLE.items():
        for p in others[start:start + n]:
            plan[split] += [(i, OTHER) for i in rng.permutation(by_person[p])[:PER_OTHER]]
        start += n
    return plan


class Rows:
    def __init__(self):
        self.crops, self.labels, self.ids, self.meas, self.boxes, self.lms = [], [], [], [], [], []

    def add(self, crop, label, iid, meas, box, lm):
        self.crops.append(crop)
        self.labels.append(label)
        self.ids.append(iid)
        self.meas.append(meas)
        self.boxes.append(np.asarray(box, np.float32))
        self.lms.append(np.asarray(lm, np.float32))


def run(args):
    rng = np.random.default_rng(SEED)
    imgs, target, names, ids = load_lfw(args.lfw_home)
    plan = choose(target, names, rng)
    det, emb = COMBINATIONS[args.combination]
    pipe = make_pipeline(det, emb)
    print(pipe, flush=True)

    rows, missed = {}, {}
    for split, items in plan.items():
        r, missed[split] = Rows(), {"plain": 0, **{k: 0 for k in AL.ALTERATIONS}}
        n_altered_others = 0
        for n, (i, label) in enumerate(items):
            img = imgs[i]
            faces = pipe.detect(img)
            if not faces:
                missed[split]["plain"] += 1
                continue
            f = S.pick_central(img, faces)
            r.add(f.crop, label, str(ids[i]), S.measure(img, faces, f), f.box, f.landmarks)
            alter_this = split in ("dev", "hidden") and (label != OTHER or n_altered_others < ALTERED_OTHERS)
            if alter_this:
                n_altered_others += label == OTHER
                for kind in AL.ALTERATIONS:
                    a = AL.apply(img, kind, f.box, f.landmarks, split)
                    af = pipe.detect(a)
                    if not af:
                        missed[split][kind] += 1
                        if label != OTHER:  # a missed Guide still counts as a failure; keep a marker row
                            r.add(None, label, f"{ids[i]}#{kind}", None, f.box, f.landmarks)
                        continue
                    g = S.pick_central(a, af)
                    r.add(g.crop, label, f"{ids[i]}#{kind}", None, g.box, g.landmarks)
            if n % 200 == 0:
                print(f"  {split}: {n}/{len(items)}", flush=True)
        rows[split] = r

    # embed (rows whose Detect missed get NaN features)
    feats = {}
    for split, r in rows.items():
        out = np.full((len(r.crops), 512), np.nan, dtype=np.float32)
        ok = [k for k, c in enumerate(r.crops) if c is not None]
        for s in range(0, len(ok), 64):
            idx = ok[s:s + 64]
            out[idx] = pipe.embed([r.crops[k] for k in idx])
        feats[split] = out

    # Slice membership: dev part in the repository, hidden part ONLY in --hidden-out
    # (hidden photo ids must never be public: LFW is public, so ids would leak the photos).
    member_path = ROOT / "data" / "slice_membership.json"
    hidden_member_path = Path(args.hidden_out).expanduser() / "slice_membership_hidden.json"
    if args.combination == "A" or not member_path.exists():
        dev_plain = [m for m in rows["dev"].meas if m is not None]
        cut = S.cutoffs(dev_plain)
        for split, path in (("dev", member_path), ("hidden", hidden_member_path)):
            part = {"cutoffs": cut, "detector": det, "images": {}}
            for iid, m in zip(rows[split].ids, rows[split].meas):
                if m is not None:
                    part["images"][iid] = {k: bool(v) for k, v in S.assign(m, cut).items()}
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(part, indent=1))
    membership = json.loads(member_path.read_text())
    if hidden_member_path.exists():
        membership["images"].update(json.loads(hidden_member_path.read_text())["images"])

    def save_split(path, split):
        r, f = rows[split], feats[split]
        sl = {f"slice_{s}": np.array([membership["images"].get(i, {}).get(s, False) for i in r.ids]) for s in NATURAL}
        for kind in AL.ALTERATIONS:
            sl[f"slice_{kind}"] = np.array([i.endswith(f"#{kind}") for i in r.ids])
        np.savez_compressed(path, features=f, labels=np.array(r.labels).astype(str), image_ids=np.array(r.ids).astype(str),
                            boxes=np.stack(r.boxes), landmarks=np.stack(r.lms), **sl)

    out = ROOT / "data" / args.combination
    out.mkdir(parents=True, exist_ok=True)
    tr = rows["train"]
    owner = np.array([GUIDES.index(lbl) for lbl in tr.labels])
    np.savez_compressed(out / "personas.npz", names=np.array(GUIDES), owner=owner, embeddings=feats["train"])
    np.savez_compressed(out / "background.npz", features=feats["background"])
    save_split(out / "calibration.npz", "calibration")
    save_split(out / "dev.npz", "dev")
    hid = Path(args.hidden_out).expanduser() / args.combination
    hid.mkdir(parents=True, exist_ok=True)
    save_split(hid / "hidden.npz", "hidden")

    if args.thumbnails:
        from PIL import Image

        tdir = ROOT / "data" / "dev_images"
        tdir.mkdir(parents=True, exist_ok=True)
        id_to_i = {str(v): k for k, v in enumerate(ids)}
        for iid in {i.split("#")[0] for i in rows["dev"].ids}:
            Image.fromarray(imgs[id_to_i[iid]]).resize((THUMB, THUMB)).save(tdir / f"{iid}.jpg", quality=85)

    def count(split, s):
        ids_ = rows[split].ids
        if s in AL.ALTERATIONS:
            return sum(i.endswith(f"#{s}") for i in ids_)
        return sum(membership["images"].get(i, {}).get(s, False) for i in ids_)

    manifest = {
        "combination": args.combination, "detect": det, "embed": emb, "seed": SEED, "guides": GUIDES,
        "per_guide": PER_GUIDE, "other_people": OTHER_PEOPLE, "per_other": PER_OTHER,
        "altered_others_per_split": ALTERED_OTHERS, "alteration_strength": AL.STRENGTH["dev"],
        "rows": {s: len(r.labels) for s, r in rows.items()},
        "missed_detection": missed,
        "slice_cutoffs": membership["cutoffs"],
        "slice_rows_dev": {s: count("dev", s) for s in NATURAL + list(AL.ALTERATIONS)},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--combination", default="A", choices=list(COMBINATIONS))
    ap.add_argument("--hidden-out", required=True, help="teacher-only folder, outside the repository")
    ap.add_argument("--lfw-home", default=str(Path.home() / "scikit_learn_data"))
    ap.add_argument("--thumbnails", action="store_true", help="write dev thumbnails for the failure gallery")
    run(ap.parse_args())
