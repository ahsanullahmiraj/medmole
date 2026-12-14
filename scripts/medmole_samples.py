"""Test images for the demo: all of data/, or the small sample in demo/ (run this file to pack it again)."""

import os
import shutil

import numpy as np
import pandas as pd
import torch
from PIL import Image

import medmole_data as md
import medmole_paths as mp

FOLDER = os.path.join(mp.ROOT, "demo")
INDEX = os.path.join(FOLDER, "samples.csv")
NOTE_VECTORS = os.path.join(FOLDER, "pad_note_vectors.npy")
CLASSES = "text_class_embeddings.pt"
PREDS = mp.path("11.3_test_predictions.npz")
PAD = "pad_ufes20"

MOE, FROZEN = "mole_e4_r8_routeimage_b0_s0__last", "frozen_s0__last"
PER_CLASS, PER_KIND = 2, 4
ALWAYS = {"dermamnist": [1958]}
SKIP = {PAD: [342]}


class FullTest:
    packed, folder = False, md.DATA

    def __init__(self):
        self.labels = {t: np.load(self.file(f"{t}_test_labels.npy")) for t in md.TASKS}
        self.images = {t: np.load(self.file(f"{t}_test_images.npy"), mmap_mode="r") for t in md.TASKS}
        self.numbers = {t: np.arange(len(self.labels[t])) for t in md.TASKS}
        self.notes = pd.read_csv(self.file(f"{PAD}_test.csv"))["text"].tolist()
        self.note_vectors = np.load(self.file(f"{PAD}_test_text.npy"))

    @classmethod
    def file(cls, name):
        return os.path.join(cls.folder, name)

    @classmethod
    def complete(cls):
        names = [f"{t}_test_{kind}.npy" for t in md.TASKS for kind in ("images", "labels")]
        names += [f"{PAD}_test.csv", f"{PAD}_test_text.npy", CLASSES]
        return all(os.path.exists(cls.file(name)) for name in names)

    def image(self, task, i):
        return np.array(self.images[task][i])


class PackedTest:
    packed, folder = True, FOLDER

    def __init__(self):
        index, saved = pd.read_csv(INDEX), np.load(PREDS)
        self.labels = {t: saved[f"true__{t}"] for t in md.TASKS}
        self.numbers = {t: index.loc[index["task"] == t, "number"].to_numpy() for t in md.TASKS}
        self.notes = dict(zip(self.numbers[PAD], index.loc[index["task"] == PAD, "notes"]))
        self.note_vectors = dict(zip(self.numbers[PAD], np.load(NOTE_VECTORS)))

    def image(self, task, i):
        return np.array(Image.open(os.path.join(FOLDER, "images", task, f"{i}.png")))


def open_test(sample=False):
    return PackedTest() if sample or not FullTest.complete() else FullTest()


def spread(numbers, n):
    return numbers[np.linspace(0, len(numbers) - 1, min(n, len(numbers))).round().astype(int)]


def choose(task, true, moe, frozen):
    usable = ~np.isin(np.arange(len(true)), SKIP.get(task, []))
    right, right0 = moe == true, frozen == true
    groups = [(right & right0 & (true == c), PER_CLASS) for c in np.unique(true)]
    groups += [(right & ~right0, PER_KIND), (~right & right0, PER_KIND), (~right, PER_KIND)]
    picks = [spread(np.flatnonzero(group & usable), n) for group, n in groups]
    return np.unique(np.concatenate([*picks, ALWAYS.get(task, [])]).astype(int))


def main():
    test, saved = FullTest(), np.load(PREDS)
    names = torch.load(test.file(CLASSES))["names"]
    rows = []
    for task in md.TASKS:
        true, moe, frozen = test.labels[task], saved[f"{MOE}__{task}"], saved[f"{FROZEN}__{task}"]
        os.makedirs(os.path.join(FOLDER, "images", task), exist_ok=True)
        chosen = choose(task, true, moe, frozen)
        for i in chosen:
            Image.fromarray(test.image(task, i)).save(
                os.path.join(FOLDER, "images", task, f"{i}.png"), optimize=True)
            rows.append(dict(task=task, number=i, true_class=names[task][true[i]],
                             frozen_answer=names[task][frozen[i]], medmole_answer=names[task][moe[i]],
                             notes=test.notes[i] if task == PAD else ""))
        print(f"  {task:12s} {len(chosen):3d} of {len(true)} test images")
    pd.DataFrame(rows).to_csv(INDEX, index=False)
    np.save(NOTE_VECTORS, test.note_vectors[[r["number"] for r in rows if r["task"] == PAD]])
    shutil.copy(test.file(CLASSES), FOLDER)
    print(f"packed {len(rows)} images into {FOLDER}")


if __name__ == "__main__":
    main()
