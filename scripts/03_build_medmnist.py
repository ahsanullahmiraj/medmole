"""Step 03: Unpack the MedMNIST .npz files into .npy files that training can read straight from disk."""

import os
import zipfile

import numpy as np
import pandas as pd

import medmole_paths as mp

DATA = mp.DATA
STEP = "03"
SIZE = 224
TASKS = ["bloodmnist", "dermamnist", "organamnist", "pathmnist"]
SPLITS = ["train", "val", "test"]
CHUNK = 2000


def read_exact(f, n):
    buf = bytearray()
    while len(buf) < n:
        part = f.read(n - len(buf))
        if not part:
            raise IOError("file ended early")
        buf += part
    return bytes(buf)


def unpack_images(npz_path, key, out_path):
    with zipfile.ZipFile(npz_path) as z, z.open(f"{key}.npy") as f:
        major, _ = np.lib.format.read_magic(f)
        read = (np.lib.format.read_array_header_1_0 if major == 1
                else np.lib.format.read_array_header_2_0)
        shape, fortran, dtype = read(f)
        assert not fortran, "unexpected Fortran-ordered array"
        tmp = out_path + ".part"
        out = np.lib.format.open_memmap(tmp, mode="w+", dtype=dtype, shape=shape)
        per_image = int(np.prod(shape[1:])) * dtype.itemsize
        for s in range(0, shape[0], CHUNK):
            n = min(CHUNK, shape[0] - s)
            out[s:s + n] = np.frombuffer(read_exact(f, n * per_image),
                                         dtype=dtype).reshape((n,) + shape[1:])
            print(f"\r  {key}: {s + n:6d}/{shape[0]}", end="", flush=True)
        out.flush()
        del out
    os.replace(tmp, out_path)
    print()
    return shape


def main():
    rows = []
    for task in TASKS:
        npz_path = os.path.join(DATA, f"{task}_{SIZE}.npz")
        print(f"\n=== {task} ===")
        for split in SPLITS:
            img_path = os.path.join(DATA, f"{task}_{split}_images.npy")
            lab_path = os.path.join(DATA, f"{task}_{split}_labels.npy")

            if os.path.exists(img_path):
                shape = np.load(img_path, mmap_mode="r").shape
                print(f"  {split}_images: already done")
            else:
                shape = unpack_images(npz_path, f"{split}_images", img_path)
            with np.load(npz_path) as d:
                labels = d[f"{split}_labels"].ravel().astype(np.int64)
            np.save(lab_path, labels)
            assert len(labels) == shape[0], "image and label counts differ"

            rows.append(dict(task=task, split=split, images=shape[0],
                             image_shape="x".join(map(str, shape[1:])),
                             gb=round(os.path.getsize(img_path) / 1e9, 2)))

        with np.load(npz_path) as d:
            original = d["val_images"]
        same = np.array_equal(original, np.load(
            os.path.join(DATA, f"{task}_val_images.npy"), mmap_mode="r"))
        print(f"  check, val split identical to the original: {same}")
        assert same, "unpacked val split differs from the .npz"
        del original

    table = pd.DataFrame(rows)
    table.to_csv(mp.path(f"{STEP}.1_medmnist_files.csv"), index=False)
    print(f"\n{table.to_string(index=False)}")
    print(f"\ntotal on disk: {table['gb'].sum():.1f} GB")
    print(f"saved {STEP}.1_medmnist_files.csv")


if __name__ == "__main__":
    main()
