"""Step 10: Measure how the router of a trained model shares each task over the experts."""

import argparse
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

import medmole_data as md
import medmole_paths as mp
import medmole_model as mm
import medmole_train as mt

STEP = "10"
SHORT = {"bloodmnist": "Blood", "dermamnist": "Derma", "organamnist": "Organ",
         "pathmnist": "Path", "pad_ufes20": "PAD"}


def load_model(run):
    ck = torch.load(mp.path(f"09.2_model_{run}.pt"), map_location="cpu",
                    weights_only=False)
    a = ck["args"]
    assert a["mode"] == "mole", "only 'mole' runs have a router to look at"
    model = mm.MedMoLE(mode="mole", n_experts=a["experts"], rank=a["rank"], top_k=a["top_k"],
                       targets=tuple(a["targets"].split(",")), head_init=a["head_init"],
                       use_text=not a["no_text"], route=a.get("route", "token"),
                       backbone=a.get("backbone", "biomedclip"))
    model.load_state_dict(ck["state"], strict=False)
    return model.to(mt.DEVICE).eval(), a, ck["epoch"]


@torch.no_grad()
def router_shares(model, max_per_task):
    shares = []
    for k, task in enumerate(md.TASKS):
        total, count = None, 0
        for x, _ in md.eval_loader(task, "val", batch_size=128, workers=4):
            x = x[:max_per_task - count].to(mt.DEVICE, non_blocking=True)
            t = torch.full((len(x),), k, device=mt.DEVICE)
            idx = torch.arange(count, count + len(x), device=mt.DEVICE)
            model.ctx["record"], model.ctx["per_image"] = True, []
            with torch.autocast(mt.DEVICE, dtype=mt.AMP_DTYPE):
                model(x, t, idx, split="val")
            g = torch.stack(model.ctx["per_image"]).float()
            total = g.sum(1).cpu() if total is None else total + g.sum(1).cpu()
            count += len(x)
            if count >= max_per_task:
                break
        shares.append(total / count)
        print(f"  {task:12s} {count:5d} val images")
    model.ctx["record"] = False
    return torch.stack(shares).numpy()


def specialisation(p):
    p = np.clip(p, 1e-12, None)
    p_e = p.mean(0)
    mi = float((p * np.log(p / p_e)).sum(1).mean())
    return mi / math.log(min(p.shape))


def plot(shares, scores, run, path):
    n_tasks, n_layers, n_exp = shares.shape
    vmax = max(0.5, float(shares.max()))
    fig, axes = plt.subplots(3, 4, figsize=(12, 8.6), sharex=True, sharey=True)
    for layer, ax in enumerate(axes.flat[:n_layers]):
        im = ax.imshow(shares[:, layer, :], cmap="Blues", vmin=0, vmax=vmax, aspect="auto")
        ax.set_title(f"layer {layer + 1}  ·  score {scores[layer]:.2f}", fontsize=10)
        ax.set_xticks(range(n_exp), [f"N{e + 1}" for e in range(n_exp)], fontsize=9)
        ax.set_yticks(range(n_tasks), [SHORT[t] for t in md.TASKS], fontsize=9)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    bar = fig.colorbar(im, ax=axes, shrink=0.6, pad=0.02)
    bar.set_label("share of the layer's notebook weight", fontsize=10)
    bar.outline.set_visible(False)
    fig.suptitle(f"Which notebooks each task uses, per layer  ({run}, val)\n"
                 f"mean specialisation score {np.mean(scores):.2f}  "
                 f"(0 = all tasks alike, 1 = own notebooks)", fontsize=12)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="mole_e4_r8_s0")
    p.add_argument("--max_per_task", type=int, default=2000)
    a = p.parse_args()

    model, args, epoch = load_model(a.run)
    print(f"=== {a.run}: best epoch {epoch}, {args['experts']} experts, "
          f"{model.n_layers} layers ===")
    shares = router_shares(model, a.max_per_task)
    n_tasks, n_layers, n_exp = shares.shape
    scores = [specialisation(shares[:, layer, :]) for layer in range(n_layers)]

    rows = [dict(task=t, layer=l + 1, **{f"notebook_{e + 1}": round(float(shares[i, l, e]), 4)
                                         for e in range(n_exp)})
            for i, t in enumerate(md.TASKS) for l in range(n_layers)]
    pd.DataFrame(rows).to_csv(mp.path(f"{STEP}.1_router_usage_{a.run}.csv"), index=False)
    pd.DataFrame(dict(layer=range(1, n_layers + 1), score=np.round(scores, 4))).to_csv(
        mp.path(f"{STEP}.3_router_specialisation_{a.run}.csv"), index=False)
    plot(shares, scores, a.run, mp.path(f"{STEP}.2_router_heatmap_{a.run}.png"))

    print("\naverage share per expert over all layers:")
    avg = pd.DataFrame(shares.mean(1).round(3), index=md.TASKS,
                       columns=[f"N{e + 1}" for e in range(n_exp)])
    print(avg.to_string())
    print("\nspecialisation score per layer (0 = all tasks alike, 1 = own experts):")
    print("  " + "  ".join(f"L{l + 1}:{s:.2f}" for l, s in enumerate(scores)))
    print(f"  mean {np.mean(scores):.3f}")
    print(f"\nsaved {STEP}.1, {STEP}.2 and {STEP}.3 files for {a.run}")


if __name__ == "__main__":
    main()
