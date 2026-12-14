"""Step 06: Check the data loader: normalisation, task mix, speed and augmentation preview."""

import json
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from huggingface_hub import hf_hub_download

import medmole_data as md
import medmole_paths as mp

STEP = "06"
HUB_REPO = "microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
STEPS, BATCH = 200, 64


def check_normalisation():
    cfg = json.load(open(hf_hub_download(HUB_REPO, "open_clip_config.json")))
    pre = cfg.get("preprocess_cfg", {})
    mean, std = pre.get("mean"), pre.get("std")
    if mean is None:
        print("normalisation: BiomedCLIP config lists none, so open_clip uses the CLIP default")
        mean, std = md.MEAN, md.STD
    same = np.allclose(mean, md.MEAN) and np.allclose(std, md.STD)
    print(f"normalisation matches BiomedCLIP: {same}  (mean {tuple(mean)}, std {tuple(std)})")
    assert same, "update MEAN/STD in medmole_data.py to the values above"


def check_training_batches():
    loader = md.train_loader(batch_size=BATCH, steps=STEPS, workers=6)
    n_classes = [int(p.labels.max()) + 1 for p in loader.dataset.parts]
    seen = np.zeros(len(md.TASKS), dtype=int)
    start = time.time()
    for b, (x, y, t, j) in enumerate(loader):
        if b == 0:
            print(f"batch: images {tuple(x.shape)} {x.dtype}, labels {tuple(y.shape)}, "
                  f"values mean {x.mean():.2f} std {x.std():.2f}")
            start = time.time()
        assert x.shape == (BATCH, 3, md.SIZE, md.SIZE) and torch.isfinite(x).all()
        for task_id in range(len(md.TASKS)):
            labels = y[t == task_id]
            assert labels.numel() == 0 or (0 <= labels.min() and labels.max() < n_classes[task_id])
        seen += np.bincount(t.numpy(), minlength=len(md.TASKS))
    speed = (STEPS - 1) * BATCH / (time.time() - start)
    print(f"loader speed: {speed:.0f} images/s  "
          f"({'keeps up with' if speed > 145 else 'SLOWER than'} the GPU's ~145/s)")

    planned = loader.sampler.p
    mix = pd.DataFrame(dict(task=md.TASKS, train_images=loader.sampler.sizes,
                            planned_pct=np.round(100 * planned, 1),
                            actual_pct=np.round(100 * seen / seen.sum(), 1)))
    print(f"\ntask mix in training batches:\n{mix.to_string(index=False)}")
    mix.to_csv(mp.path(f"{STEP}.2_task_mix.csv"), index=False)


def check_val_batches():
    print("\nval splits:")
    for task in md.TASKS:
        x, y = next(iter(md.eval_loader(task, "val", workers=2)))
        print(f"  {task:12s} {len(md.TaskData(task, 'val')):6d} images, "
              f"first batch {tuple(x.shape)}")


def preview_augmentation():
    def show(x):
        img = x * torch.tensor(md.STD)[:, None, None] + torch.tensor(md.MEAN)[:, None, None]
        return img.clamp(0, 1).permute(1, 2, 0).numpy()

    fig, axes = plt.subplots(len(md.TASKS), 5, figsize=(10, 2.1 * len(md.TASKS)))
    torch.manual_seed(0)
    for r, task in enumerate(md.TASKS):
        plain, aug = md.TaskData(task, "train"), md.TaskData(task, "train", augment=True)
        i = len(plain) // 2
        views = [plain[i][0]] + [aug[i][0] for _ in range(4)]
        for c, v in enumerate(views):
            axes[r, c].imshow(show(v))
            axes[r, c].axis("off")
        axes[r, 0].set_title(f"{task} (original)", fontsize=8, loc="left")
    fig.tight_layout()
    fig.savefig(mp.path(f"{STEP}.1_augmentation_preview.png"), dpi=110)
    plt.close(fig)
    print(f"\nsaved {STEP}.1_augmentation_preview.png and {STEP}.2_task_mix.csv")


if __name__ == "__main__":
    check_normalisation()
    check_training_batches()
    check_val_batches()
    preview_augmentation()
