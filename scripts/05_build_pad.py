"""Step 05: Build PAD-UFES-20: split by patient, resize the photos and write one sentence of notes per photo."""

import glob
import os

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

import medmole_paths as mp

DATA = mp.DATA
PAD = os.path.join(DATA, "pad_ufes20")
STEP = "05"
SIZE = 224
SEED = 0


def yes_no(value, yes, no, unknown):
    v = str(value).strip()
    return yes if v == "True" else no if v == "False" else unknown


def sentence(row):
    return " ".join([
        f"Patient aged {int(row['age'])}.",
        f"Lesion on the {str(row['region']).strip().lower()}.",
        yes_no(row["itch"], "It itches.", "It does not itch.", "Itching unknown."),
        yes_no(row["hurt"], "It hurts.", "It does not hurt.", "Pain unknown."),
        yes_no(row["bleed"], "It has bled.", "It has not bled.", "Bleeding unknown."),
        yes_no(row["elevation"], "It is raised.", "It is flat.", "Elevation unknown."),
    ])


def load_photo(path):
    img = Image.open(path).convert("RGB")
    w, h = img.size
    scale = SIZE / min(w, h)
    img = img.resize((max(SIZE, round(w * scale)), max(SIZE, round(h * scale))),
                     Image.Resampling.BICUBIC)
    w, h = img.size
    left, top = (w - SIZE) // 2, (h - SIZE) // 2
    return np.asarray(img.crop((left, top, left + SIZE, top + SIZE)))


def patient_split(meta):
    y, groups = meta["diagnostic"].to_numpy(), meta["patient_id"].to_numpy()
    split = np.full(len(meta), "train", dtype=object)

    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    rest, test = next(outer.split(meta, y, groups))
    split[test] = "test"

    inner = StratifiedGroupKFold(n_splits=8, shuffle=True, random_state=SEED)
    _, val = next(inner.split(rest, y[rest], groups[rest]))
    split[rest[val]] = "val"
    return split


def main():
    meta = pd.read_csv(os.path.join(PAD, "metadata.csv"))
    files = {os.path.basename(p): p
             for p in glob.glob(os.path.join(PAD, "images", "**", "*.png"), recursive=True)}
    classes = sorted(meta["diagnostic"].unique())
    print(f"{len(meta)} photos, {meta['patient_id'].nunique()} patients, classes: {classes}")

    meta["split"] = patient_split(meta)
    meta["label"] = meta["diagnostic"].map({c: i for i, c in enumerate(classes)})
    meta["text"] = meta.apply(sentence, axis=1)

    sets = {s: set(meta.loc[meta["split"] == s, "patient_id"]) for s in ("train", "val", "test")}
    assert not (sets["train"] & sets["val"] or sets["train"] & sets["test"]
                or sets["val"] & sets["test"]), "a patient landed in two piles"
    print("check, no patient in two piles: True")

    for split in ("train", "val", "test"):
        part = meta[meta["split"] == split].reset_index(drop=True)
        images = np.lib.format.open_memmap(
            os.path.join(DATA, f"pad_ufes20_{split}_images.npy"), mode="w+",
            dtype=np.uint8, shape=(len(part), SIZE, SIZE, 3))
        for i, img_id in enumerate(part["img_id"]):
            images[i] = load_photo(files[img_id])
            if (i + 1) % 50 == 0 or i + 1 == len(part):
                print(f"\r  {split}: {i + 1:5d}/{len(part)} photos", end="", flush=True)
        images.flush()
        del images
        print()
        np.save(os.path.join(DATA, f"pad_ufes20_{split}_labels.npy"),
                part["label"].to_numpy(np.int64))
        part[["img_id", "patient_id", "diagnostic", "label", "text"]].to_csv(
            os.path.join(DATA, f"pad_ufes20_{split}.csv"), index=False)

    counts = pd.crosstab(meta["diagnostic"], meta["split"])[["train", "val", "test"]]
    counts.loc["total"] = counts.sum()
    print(f"\nphotos per pile:\n{counts}")
    counts.to_csv(mp.path(f"{STEP}.1_pad_splits.csv"))

    print("\nexample sentences:")
    for _, row in meta.groupby("diagnostic").head(1).iterrows():
        print(f"  [{row['diagnostic']}] {row['text']}")
    print(f"\nsaved {STEP}.1_pad_splits.csv")


if __name__ == "__main__":
    main()
