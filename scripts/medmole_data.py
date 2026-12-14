"""Datasets, task-balanced sampling and data loaders shared by the numbered scripts."""

import os

import numpy as np
import torch
import torchvision.transforms.v2 as T
from torch.utils.data import DataLoader, Dataset, Sampler

import medmole_paths as mp

DATA = mp.DATA
TASKS = ["bloodmnist", "dermamnist", "organamnist", "pathmnist", "pad_ufes20"]
SIZE = 224

MEAN = (0.48145466, 0.4578275, 0.40821073)
STD = (0.26862954, 0.26130258, 0.27577711)


def make_augment(task):
    if task == "organamnist":
        return T.Compose([
            T.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.9, 1.1)),
            T.ColorJitter(brightness=0.2, contrast=0.2),
        ])
    return T.Compose([
        T.RandomResizedCrop(SIZE, scale=(0.8, 1.0), antialias=True),
        T.RandomHorizontalFlip(),
        T.RandomVerticalFlip(),
        T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
    ])


class TaskData(Dataset):
    def __init__(self, task, split, augment=False):
        self.task = task
        self.path = os.path.join(DATA, f"{task}_{split}_images.npy")
        self.labels = np.load(os.path.join(DATA, f"{task}_{split}_labels.npy"))
        self.images = None
        self.augment = make_augment(task) if augment else None
        self.rotate = augment and task != "organamnist"
        self.norm = T.Normalize(MEAN, STD)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        if self.images is None:
            self.images = np.load(self.path, mmap_mode="r")
        x = torch.from_numpy(np.array(self.images[i]))
        x = x.unsqueeze(0) if x.ndim == 2 else x.permute(2, 0, 1)
        if self.augment is not None:
            x = self.augment(x)
            if self.rotate:
                x = torch.rot90(x, int(torch.randint(4, ())), dims=(1, 2))
        if x.shape[0] == 1:
            x = x.expand(3, -1, -1)
        x = self.norm(x.float() / 255)
        return x.contiguous(), int(self.labels[i])


class MultiTaskData(Dataset):
    def __init__(self, split, augment=False, tasks=TASKS):
        self.tasks = list(tasks)
        self.parts = [TaskData(t, split, augment) for t in self.tasks]
        self.offsets = np.cumsum([0] + [len(p) for p in self.parts])

    def __len__(self):
        return int(self.offsets[-1])

    def __getitem__(self, i):
        t = int(np.searchsorted(self.offsets, i, side="right") - 1)
        j = int(i - self.offsets[t])
        x, y = self.parts[t][j]
        return x, y, t, j


class BalancedSampler(Sampler):
    def __init__(self, data, steps, batch_size, alpha=0.5, seed=0):
        super().__init__()
        self.sizes = np.diff(data.offsets)
        self.offsets = data.offsets[:-1]
        p = self.sizes.astype(float) ** alpha
        self.p = p / p.sum()
        self.n = steps * batch_size
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return self.n

    def __iter__(self):
        tasks = self.rng.choice(len(self.p), self.n, p=self.p)
        within = (self.rng.random(self.n) * self.sizes[tasks]).astype(np.int64)
        return iter((self.offsets[tasks] + within).tolist())


def train_loader(batch_size=64, steps=1000, alpha=0.5, workers=6, seed=0):
    data = MultiTaskData("train", augment=True)
    sampler = BalancedSampler(data, steps, batch_size, alpha, seed)
    return DataLoader(data, batch_size=batch_size, sampler=sampler, num_workers=workers,
                      pin_memory=True, drop_last=True, persistent_workers=workers > 0)


def eval_loader(task, split, batch_size=128, workers=4):
    return DataLoader(TaskData(task, split, augment=False), batch_size=batch_size,
                      shuffle=False, num_workers=workers, pin_memory=True)
