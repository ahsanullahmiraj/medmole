"""Step 02: Test BiomedCLIP without training (zero-shot) and measure GPU speed and memory per batch size."""

import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from medmnist import INFO
from open_clip import create_model_from_pretrained, get_tokenizer
from sklearn.metrics import f1_score

import medmole_paths as mp

DATA = mp.DATA
STEP = "02"
TASKS = ["bloodmnist", "dermamnist", "organamnist", "pathmnist"]
HUB = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
N_EVAL = 1000
TRAIN_IMAGES = 143523

TEMPLATES = {
    "bloodmnist": "a microscopy image of a blood cell: {}",
    "dermamnist": "a dermatoscopy image of a skin lesion: {}",
    "organamnist": "an abdominal CT scan showing the {}",
    "pathmnist": "a histopathology image of colorectal tissue: {}",
}


def describe(model):
    def millions(m):
        return sum(p.numel() for p in m.parameters()) / 1e6

    print(f"image half (ViT-B/16):  {millions(model.visual):6.1f} M numbers")
    print(f"text half (PubMedBERT): {millions(model.text):6.1f} M numbers")


@torch.no_grad()
def zero_shot(model, preprocess, tokenizer):
    model.eval()
    rows = []
    for flag in TASKS:
        labels = INFO[flag]["label"]
        names = [labels[str(i)] for i in range(len(labels))]
        prompts = [TEMPLATES[flag].format(n.replace("-", " ")) for n in names]
        text = tokenizer(prompts, context_length=256).to("cuda")
        t = F.normalize(model.encode_text(text).float(), dim=-1)

        with np.load(os.path.join(DATA, f"{flag}_224.npz")) as d:
            x, y = d["val_images"], d["val_labels"].ravel()
        idx = np.random.default_rng(0).choice(len(y), min(N_EVAL, len(y)), replace=False)

        preds = []
        for s in range(0, len(idx), 100):
            batch = torch.stack([preprocess(Image.fromarray(x[i]).convert("RGB"))
                                 for i in idx[s:s + 100]]).to("cuda")
            with torch.autocast("cuda", dtype=torch.float16):
                v = model.encode_image(batch)
            v = F.normalize(v.float(), dim=-1)
            preds.append((v @ t.T).argmax(1).cpu().numpy())
        preds, truth = np.concatenate(preds), y[idx]

        acc = (preds == truth).mean()
        f1 = f1_score(truth, preds, average="macro", zero_division=0)
        guess = 1 / len(names)
        majority = np.bincount(truth).max() / len(truth)
        print(f"{flag:12s} acc {acc:6.1%}  macro-F1 {f1:5.3f}  "
              f"(random guess {guess:5.1%}, always-majority {majority:5.1%})")
        rows.append(dict(task=flag, n_images=len(idx), accuracy=round(acc, 4),
                         macro_f1=round(f1, 4), random_guess=round(guess, 4),
                         always_majority=round(majority, 4)))
    return rows


class FourLoRA(nn.Module):
    def __init__(self, base, n=4, r=8):
        super().__init__()
        self.base = base
        self.A = nn.Parameter(torch.randn(n, base.in_features, r) * 0.01)
        self.B = nn.Parameter(torch.zeros(n, r, base.out_features))

    def forward(self, x):
        h = torch.einsum("bti,nir->btnr", x, self.A)
        return self.base(x) + torch.einsum("btnr,nro->bto", h, self.B) / self.A.shape[0]


def gpu_benchmark(model):
    vis = model.visual
    for p in model.parameters():
        p.requires_grad_(False)
    for name, mod in list(vis.named_modules()):
        if name.endswith("attn.qkv"):
            parent = vis.get_submodule(name.rsplit(".", 1)[0])
            setattr(parent, "qkv", FourLoRA(mod).to("cuda"))
    params = [p for p in vis.parameters() if p.requires_grad]
    print(f"trainable LoRA numbers: {sum(p.numel() for p in params) / 1e6:.2f} M")
    vis.train()

    rows = []
    for bs in (16, 32, 48, 64):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        opt = torch.optim.AdamW(params, lr=1e-4)
        x = torch.randn(bs, 3, 224, 224, device="cuda")
        try:
            for step in range(13):
                if step == 3:
                    torch.cuda.synchronize()
                    t0 = time.time()
                with torch.autocast("cuda", dtype=torch.float16):
                    loss = vis(x).float().pow(2).mean()
                loss.backward()
                opt.step()
                opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
        except torch.cuda.OutOfMemoryError:
            print(f"batch {bs:3d}: out of GPU memory")
            break
        speed = bs * 10 / (time.time() - t0)
        peak = torch.cuda.max_memory_allocated() / 1024**3
        epoch = TRAIN_IMAGES / speed / 60
        print(f"batch {bs:3d}: {speed:6.1f} images/s, peak {peak:4.2f} GB, "
              f"~{epoch:4.0f} min per epoch")
        rows.append(dict(batch=bs, images_per_s=round(speed, 1),
                         peak_gb=round(peak, 2), epoch_min=round(epoch)))
    return rows


def main():
    if not torch.cuda.is_available():
        raise SystemExit("No GPU visible: activate the medmole env in WSL and retry.")
    print("loading BiomedCLIP (the first run downloads ~800 MB) ...")
    model, preprocess = create_model_from_pretrained(HUB)
    tokenizer = get_tokenizer(HUB)
    model = model.to("cuda")
    describe(model)

    print("\n--- zero-shot test: no training at all ---")
    zs = pd.DataFrame(zero_shot(model, preprocess, tokenizer))
    zs.to_csv(mp.path(f"{STEP}.1_zeroshot.csv"), index=False)

    print("\n--- GPU test at 224px, 4 LoRA experts per block ---")
    model.text.to("cpu")
    bench = pd.DataFrame(gpu_benchmark(model))
    bench.to_csv(mp.path(f"{STEP}.2_gpu_benchmark.csv"), index=False)
    print(f"\nsaved {STEP}.1_zeroshot.csv and {STEP}.2_gpu_benchmark.csv")


if __name__ == "__main__":
    main()
