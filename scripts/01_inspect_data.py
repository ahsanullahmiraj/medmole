"""Step 01: Inspect the five datasets: split sizes, class balance, missing values and sample images."""

import glob
import os
import zipfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from medmnist import INFO
from PIL import Image

import medmole_paths as mp

DATA = mp.DATA
PAD = os.path.join(DATA, "pad_ufes20")
STEP = "01"
SIZE = 224
TASKS = ["bloodmnist", "dermamnist", "organamnist", "pathmnist"]
SPLITS = ["train", "val", "test"]


def npz_shape(path, key):
    with zipfile.ZipFile(path) as z, z.open(f"{key}.npy") as f:
        major, _ = np.lib.format.read_magic(f)
        read = (np.lib.format.read_array_header_1_0 if major == 1
                else np.lib.format.read_array_header_2_0)
        shape, _, dtype = read(f)
    return shape, dtype


def save_grid(images, titles, name, suptitle):
    cols = len(titles)
    fig, axes = plt.subplots(2, cols, figsize=(1.9 * cols, 4.4))
    for c in range(cols):
        for r in range(2):
            img = images[c][r]
            axes[r, c].imshow(img, cmap="gray" if img.ndim == 2 else None)
            axes[r, c].axis("off")
        axes[0, c].set_title(titles[c][:16], fontsize=8)
    fig.suptitle(suptitle, fontsize=12)
    out = mp.path(name)
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {name}")


def inspect_medmnist(flag, rows):
    path = os.path.join(DATA, f"{flag}_{SIZE}.npz")
    names = INFO[flag]["label"]
    n_classes = len(names)
    print(f"\n=== {flag} | {n_classes} classes ===")

    with np.load(path) as d:
        labels = {s: d[f"{s}_labels"].ravel() for s in SPLITS}
        for s in SPLITS:
            shape, dtype = npz_shape(path, f"{s}_images")
            print(f"{s:5s}: {shape[0]:6d} images of {shape[1:]} {dtype}")
        x_val = d["val_images"]

    for s in SPLITS:
        counts = np.bincount(labels[s], minlength=n_classes)
        for i, c in enumerate(counts):
            rows.append(dict(dataset=flag, split=s, class_id=i,
                             class_name=names[str(i)], count=int(c)))

    counts = np.bincount(labels["train"], minlength=n_classes)
    print("train class balance:")
    for i, c in enumerate(counts):
        print(f"  {i:2d}  {names[str(i)][:45]:45s} {c:6d}  ({c / counts.sum():5.1%})")

    rng = np.random.default_rng(0)
    y_val = labels["val"]
    picks = [[x_val[j] for j in rng.choice(np.where(y_val == i)[0], 2, replace=False)]
             for i in range(n_classes)]
    titles = [names[str(i)] for i in range(n_classes)]
    save_grid(picks, titles, f"{STEP}.{TASKS.index(flag) + 1}_samples_{flag}.png", flag)


def inspect_pad(rows):
    meta = pd.read_csv(os.path.join(PAD, "metadata.csv"))
    files = {os.path.basename(p): p
             for p in glob.glob(os.path.join(PAD, "images", "**", "*.png"), recursive=True)}
    print("\n=== pad_ufes20 ===")
    print(f"{len(meta)} rows in metadata.csv, {len(files)} image files on disk")
    print(f"patients: {meta['patient_id'].nunique()}, lesions: {meta['lesion_id'].nunique()}")
    per_patient = meta.groupby("patient_id").size()
    print(f"images per patient: mean {per_patient.mean():.1f}, max {per_patient.max()}")
    missing = set(meta["img_id"]) - set(files)
    print(f"metadata rows without an image file: {len(missing)}")

    print(f"\ncolumns ({len(meta.columns)}): {', '.join(meta.columns)}")

    counts = meta["diagnostic"].value_counts()
    print("\ndiagnosis balance:")
    for dx, c in counts.items():
        print(f"  {dx:5s} {c:5d}  ({c / len(meta):5.1%})")
        rows.append(dict(dataset="pad_ufes20", split="all", class_id=None,
                         class_name=dx, count=int(c)))

    print("\nmissing values per column (only columns with any):")
    na = meta.isna().sum()
    for col, n in na[na > 0].sort_values(ascending=False).items():
        print(f"  {col:22s} {n:5d}  ({n / len(meta):5.1%})")

    print("\nleak check, share biopsied per diagnosis:")
    print(pd.crosstab(meta["diagnostic"], meta["biopsed"], normalize="index").round(2))

    rng = np.random.default_rng(0)
    dxs = sorted(counts.index)
    picks = []
    for dx in dxs:
        ids = meta.loc[meta["diagnostic"] == dx, "img_id"].to_numpy()
        chosen = rng.choice(ids, 2, replace=False)
        picks.append([np.asarray(Image.open(files[i]).convert("RGB").resize((224, 224)))
                      for i in chosen])
    save_grid(picks, dxs, f"{STEP}.5_samples_pad_ufes20.png", "pad_ufes20")


if __name__ == "__main__":
    rows = []
    for flag in TASKS:
        inspect_medmnist(flag, rows)
    inspect_pad(rows)
    pd.DataFrame(rows).to_csv(mp.path(f"{STEP}.6_class_counts.csv"), index=False)
    print(f"\nsaved {STEP}.6_class_counts.csv")
