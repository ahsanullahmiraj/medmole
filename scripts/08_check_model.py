"""Step 08: Check the model before training: sizes, zero-shot match at the start and an overfit test."""

import os
import time

import pandas as pd
import torch
import torch.nn.functional as F
from open_clip import create_model_from_pretrained

import medmole_data as md
import medmole_paths as mp
import medmole_model as mm

STEP = "08"


def model_sizes():
    print("--- 1. sizes per mode ---")
    rows = []
    for mode in mm.MODES:
        model = mm.MedMoLE(mode=mode)
        trainable = sum(p.numel() for p in model.trainable())
        frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
        rows.append(dict(mode=mode, layers_with_notebooks=model.n_layers, trainable=trainable,
                         frozen=frozen, trainable_pct=round(100 * trainable / (trainable + frozen), 2)))
        print(f"  {mode:14s} trains {trainable / 1e6:5.2f} M of {(trainable + frozen) / 1e6:5.1f} M "
              f"({rows[-1]['trainable_pct']:.2f}%), layers with experts: {model.n_layers}")
        del model
    pd.DataFrame(rows).to_csv(mp.path(f"{STEP}.1_model_sizes.csv"), index=False)


@torch.no_grad()
def start_test():
    print("\n--- 2. start test: untrained MedMoLE vs plain BiomedCLIP zero-shot ---")
    model = mm.MedMoLE(mode="mole").cuda().eval()
    clip, _ = create_model_from_pretrained(mm.HUB)
    plain = clip.visual.cuda().eval()
    text = torch.load(os.path.join(md.DATA, "text_class_embeddings.pt"))
    scale = model.logit_scale.exp()
    ok = True
    for k, task in enumerate(md.TASKS):
        x, _ = next(iter(md.eval_loader(task, "val", batch_size=32, workers=2)))
        x = x.cuda()
        t = torch.full((len(x),), k, device="cuda")
        _, ours = model(x, t, torch.arange(len(x), device="cuda"), split="val")[k]
        ref = scale * F.normalize(plain(x).float(), dim=-1) @ text["emb"][task].cuda().T
        diff = (ours - ref).abs().max().item()
        same = bool((ours.argmax(1) == ref.argmax(1)).all())
        ok &= same and diff < 1e-2
        print(f"  {task:12s} same answers: {same}, largest score difference {diff:.1e}")
    print(f"  start test passed: {ok}")
    assert ok, "untrained MedMoLE should match zero-shot BiomedCLIP"
    del model, clip, plain
    torch.cuda.empty_cache()


def overfit_test(steps=150):
    print("\n--- 3. overfit test: MedMoLE on one fixed batch of 64 ---")
    torch.manual_seed(0)
    model = mm.MedMoLE(mode="mole").cuda().train()
    x, y, t, j = next(iter(md.train_loader(batch_size=64, steps=1, workers=2)))
    x, y, t, j = (v.cuda() for v in (x, y, t, j))
    opt = torch.optim.AdamW(model.trainable(), lr=1e-3, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda")
    torch.cuda.reset_peak_memory_stats()
    rows = []
    for step in range(steps + 1):
        if step == 5:
            torch.cuda.synchronize()
            t0 = time.time()
        with torch.autocast("cuda", dtype=torch.float16):
            out = model(x, t, j)
            ce = sum(F.cross_entropy(lg, y[r], reduction="sum") for r, lg in out.values()) / len(x)
            loss = ce + 0.01 * model.balance_loss()
        acc = sum((lg.argmax(1) == y[r]).sum().item() for r, lg in out.values()) / len(x)
        if step % 25 == 0:
            print(f"  step {step:3d}: loss {ce.item():.4f}, batch accuracy {acc:6.1%}")
            rows.append(dict(step=step, loss=round(ce.item(), 5), batch_accuracy=round(acc, 4)))
        if step == steps:
            break
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
    torch.cuda.synchronize()
    speed = (steps - 5) * len(x) / (time.time() - t0)
    peak = torch.cuda.max_memory_allocated() / 1024 ** 3
    print(f"  training step: {speed:.0f} images/s, peak GPU memory {peak:.2f} GB")
    pd.DataFrame(rows).to_csv(mp.path(f"{STEP}.2_overfit_curve.csv"), index=False)
    return model, x, t, j


@torch.no_grad()
def nurse_check(model, x, t, j):
    print("\n--- 4. router check: average share of each expert, per task, on that batch ---")
    model.eval()
    model.ctx["record"], model.ctx["per_image"] = True, []
    model(x, t, j)
    per_image = torch.stack(model.ctx["per_image"]).mean(0)
    model.ctx["record"] = False
    rows = {md.TASKS[k]: per_image[t == k].mean(0).cpu().numpy().round(2)
            for k in t.unique().tolist()}
    table = pd.DataFrame(rows, index=[f"expert {e + 1}" for e in range(per_image.shape[1])]).T
    print(table.to_string())
    print(f"\nsaved {STEP}.1_model_sizes.csv and {STEP}.2_overfit_curve.csv")


if __name__ == "__main__":
    model_sizes()
    start_test()
    nurse_check(*overfit_test())
