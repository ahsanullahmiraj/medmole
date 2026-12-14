"""Step 09: Train one setup on all five tasks, checking the validation split after every epoch."""

import argparse
import os
import time

import numpy as np
import pandas as pd
import torch

import medmole_data as md
import medmole_paths as mp
import medmole_model as mm
import medmole_train as mt

STEP = "09"


def get_args():
    a = argparse.ArgumentParser()
    a.add_argument("--mode", default="mole", choices=mm.MODES)
    a.add_argument("--experts", type=int, default=4)
    a.add_argument("--rank", type=int, default=8)
    a.add_argument("--top_k", type=int, default=0, help="0 = every expert, weighted")
    a.add_argument("--route", default="token", choices=["token", "image"],
                   help="the router chooses per patch (token) or once per image")
    a.add_argument("--targets", default="qkv", help="comma list: qkv,proj,fc1,fc2")
    a.add_argument("--head_init", default="text", choices=["text", "random"])
    a.add_argument("--backbone", default="biomedclip", choices=mm.BACKBONES,
                   help="the frozen backbone: BiomedCLIP or an ImageNet ViT-B/16")
    a.add_argument("--no_text", action="store_true", help="PAD-UFES-20 from photos only")
    a.add_argument("--epochs", type=int, default=15)
    a.add_argument("--steps", type=int, default=1000, help="batches per epoch")
    a.add_argument("--batch", type=int, default=64)
    a.add_argument("--lr", type=float, default=5e-4)
    a.add_argument("--alpha", type=float, default=0.5, help="task sampling: 0 equal, 1 by size")
    a.add_argument("--balance", type=float, default=0.01, help="weight of the load-balancing loss")
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--workers", type=int, default=6)
    a.add_argument("--name", default="", help="override the automatic run name")
    a.add_argument("--smoke", action="store_true", help="2 epochs x 50 steps, to test the pipeline")
    a.add_argument("--resume", action="store_true",
                   help="carry on from the last finished epoch if this run was interrupted")
    args = a.parse_args()
    if args.smoke:
        args.epochs, args.steps = 2, 50
    if args.backbone != "biomedclip" and args.head_init == "text":
        print("note: the ImageNet model has no text half, so its task heads start random")
        args.head_init = "random"
    return args


def safe_save(obj, path):
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)


def run_name(a):
    if a.name:
        return a.name
    parts = [a.mode]
    if a.mode in ("mole", "mole_avg"):
        parts.append(f"e{a.experts}")
    if a.mode != "frozen":
        parts.append(f"r{a.rank}")
    if a.top_k:
        parts.append(f"k{a.top_k}")
    if a.route != "token":
        parts.append(f"route{a.route}")
    if a.balance != 0.01:
        parts.append(f"b{a.balance:g}")
    if a.backbone != "biomedclip":
        parts.append("imnet")
    if a.targets != "qkv":
        parts.append(a.targets.replace(",", "-"))
    if a.head_init == "random":
        parts.append("randhead")
    if a.no_text:
        parts.append("imgonly")
    if a.alpha != 0.5:
        parts.append(f"a{a.alpha:g}")
    parts.append(f"s{a.seed}")
    return ("smoke_" if a.smoke else "") + "_".join(parts)


def main():
    a = get_args()
    name = run_name(a)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    print(f"=== run {name} on {mt.DEVICE} ===")

    model = mm.MedMoLE(mode=a.mode, n_experts=a.experts, rank=a.rank, top_k=a.top_k,
                       targets=tuple(a.targets.split(",")), head_init=a.head_init,
                       use_text=not a.no_text, route=a.route, backbone=a.backbone).to(mt.DEVICE)
    n_train = sum(p.numel() for p in model.trainable())
    print(f"trainable numbers: {n_train / 1e6:.2f} M")

    loader = md.train_loader(a.batch, a.steps, a.alpha, a.workers, a.seed)
    weights = mt.class_weights()
    opt = mt.make_optimizer(model, a.lr)
    sched = mt.make_schedule(opt, a.epochs * a.steps)
    scaler = torch.amp.GradScaler(mt.DEVICE, enabled=mt.DEVICE == "cuda")

    log_path = mp.path(f"{STEP}.1_log_{name}.csv")
    model_path = mp.path(f"{STEP}.2_model_{name}.pt")
    last_path = mp.path(f"{STEP}.2_last_{name}.pt")
    rows, best, first_epoch, minutes_before, start = [], -1.0, 1, 0.0, time.time()

    def save_last(epoch, finished=False):
        safe_save(dict(state=mt.trainable_state(model), opt=opt.state_dict(),
                       sched=sched.state_dict(), scaler=scaler.state_dict(),
                       sampler_rng=loader.sampler.rng.bit_generator.state,
                       torch_rng=torch.get_rng_state(),
                       cuda_rng=torch.cuda.get_rng_state_all() if mt.DEVICE == "cuda" else None,
                       rows=rows, best=best, epoch=epoch, finished=finished,
                       minutes=minutes_before + (time.time() - start) / 60), last_path)

    if a.resume and os.path.exists(last_path):
        ck = torch.load(last_path, map_location="cpu", weights_only=False)
        if ck["finished"]:
            print("this run has already finished; nothing to do")
            return
        model.load_state_dict(ck["state"], strict=False)
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        loader.sampler.rng.bit_generator.state = ck["sampler_rng"]
        torch.set_rng_state(ck["torch_rng"])
        if ck["cuda_rng"] is not None and mt.DEVICE == "cuda":
            torch.cuda.set_rng_state_all(ck["cuda_rng"])
        rows, best, first_epoch, minutes_before = ck["rows"], ck["best"], ck["epoch"] + 1, ck["minutes"]
        print(f"resuming after epoch {ck['epoch']} (best mean val F1 so far {best:.4f})")

    for epoch in range(first_epoch, a.epochs + 1):
        model.train()
        ce_sum = bal_sum = 0.0
        for step, (x, y, t, j) in enumerate(loader, 1):
            x, y, t, j = (v.to(mt.DEVICE, non_blocking=True) for v in (x, y, t, j))
            with torch.autocast(mt.DEVICE, dtype=mt.AMP_DTYPE):
                out = model(x, t, j)
                ce = mt.batch_loss(out, y, weights)
                bal = model.balance_loss()
                loss = ce + a.balance * bal
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.trainable(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            ce_sum, bal_sum = ce_sum + ce.item(), bal_sum + bal.item()
            if step % 100 == 0 or step == a.steps:
                print(f"\r  epoch {epoch}/{a.epochs}  step {step}/{a.steps}  "
                      f"loss {ce_sum / step:.4f}  lr {sched.get_last_lr()[0]:.2e}", end="", flush=True)
        print()

        val = mt.evaluate(model, "val")
        mean_f1 = float(np.mean([v["f1"] for v in val.values()]))
        mean_acc = float(np.mean([v["acc"] for v in val.values()]))
        row = dict(epoch=epoch, train_loss=round(ce_sum / a.steps, 5),
                   balance_loss=round(bal_sum / a.steps, 5), mean_acc=round(mean_acc, 4),
                   mean_f1=round(mean_f1, 4),
                   minutes=round(minutes_before + (time.time() - start) / 60, 1))
        for task, v in val.items():
            row[f"{task}_acc"], row[f"{task}_f1"] = round(v["acc"], 4), round(v["f1"], 4)
        rows.append(row)
        pd.DataFrame(rows).to_csv(log_path, index=False)

        marker = ""
        if mean_f1 > best:
            best, marker = mean_f1, "  <- best so far, saved"
            safe_save(dict(state=mt.trainable_state(model), args=vars(a), epoch=epoch,
                           val=val, name=name), model_path)
        save_last(epoch)
        print("  val  " + "  ".join(f"{t[:5]} {v['acc']:.3f}/{v['f1']:.3f}" for t, v in val.items())
              + f"  | mean F1 {mean_f1:.4f}{marker}")

    best_row = max(rows, key=lambda r: r["mean_f1"])
    summary = dict(run=name, **{k: v for k, v in vars(a).items()
                                if k not in ("workers", "name", "resume")},
                   trainable=n_train, best_epoch=best_row["epoch"],
                   **{k: v for k, v in best_row.items() if k not in ("epoch", "train_loss", "balance_loss")})
    path = mp.path(f"{STEP}.3_summary.csv")
    old = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()
    if len(old):
        old = old[old["run"] != name]
    pd.concat([old, pd.DataFrame([summary])], ignore_index=True).to_csv(path, index=False)
    save_last(a.epochs, finished=True)
    print(f"\ndone in {rows[-1]['minutes']:.0f} min; best epoch {best_row['epoch']} "
          f"(mean val F1 {best_row['mean_f1']:.4f})")
    print(f"saved {os.path.basename(log_path)}, {os.path.basename(model_path)}, {STEP}.3_summary.csv")


if __name__ == "__main__":
    main()
