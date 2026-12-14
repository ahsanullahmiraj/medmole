"""Loss, optimizer, schedule and evaluation shared by the numbered scripts."""

import math

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score

import medmole_data as md

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
AMP_DTYPE = torch.float16 if DEVICE == "cuda" else torch.bfloat16


def class_weights(power=0.5):
    weights = []
    for task in md.TASKS:
        counts = np.bincount(np.load(f"{md.DATA}/{task}_train_labels.npy")).astype(float)
        w = (1.0 / counts) ** power
        w *= counts.sum() / (w * counts).sum()
        weights.append(torch.tensor(w, dtype=torch.float32, device=DEVICE))
    return weights


def batch_loss(out, y, weights):
    total = sum(F.cross_entropy(logits, y[rows], weight=weights[k], reduction="sum")
                for k, (rows, logits) in out.items())
    return total / len(y)


def make_optimizer(model, lr, weight_decay=0.01):
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        plain = name.startswith("heads") or name == "logit_scale" or name.endswith("bias")
        (no_decay if plain else decay).append(p)
    return torch.optim.AdamW([{"params": decay, "weight_decay": weight_decay},
                              {"params": no_decay, "weight_decay": 0.0}], lr=lr)


def make_schedule(opt, total_steps, warmup=300):
    def factor(step):
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total_steps - warmup)))
    return torch.optim.lr_scheduler.LambdaLR(opt, factor)


@torch.no_grad()
def evaluate(model, split="val", batch_size=128, workers=4, keep_predictions=False):
    model.eval()
    results = {}
    for k, task in enumerate(md.TASKS):
        preds, truth, offset = [], [], 0
        for x, y in md.eval_loader(task, split, batch_size, workers):
            x = x.to(DEVICE, non_blocking=True)
            t = torch.full((len(x),), k, device=DEVICE)
            idx = torch.arange(offset, offset + len(x), device=DEVICE)
            offset += len(x)
            with torch.autocast(DEVICE, dtype=AMP_DTYPE):
                _, logits = model(x, t, idx, split=split)[k]
            preds.append(logits.argmax(1).cpu())
            truth.append(y)
        p, y = torch.cat(preds).numpy(), torch.cat(truth).numpy()
        results[task] = dict(acc=float((p == y).mean()),
                             f1=float(f1_score(y, p, average="macro", zero_division=0)))
        if keep_predictions:
            results[task].update(pred=p, true=y)
    return results


def trainable_state(model):
    return {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}
