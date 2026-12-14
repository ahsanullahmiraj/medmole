"""Step 11: Score every trained run on the test split, best and last checkpoint."""

import argparse
import glob
import os
import re
import time

import numpy as np
import pandas as pd
import torch

import medmole_data as md
import medmole_paths as mp
import medmole_model as mm
import medmole_train as mt

STEP = "11"
RESULTS = mp.path(f"{STEP}.1_test_results.csv")
SUMMARY = mp.path(f"{STEP}.2_test_summary.csv")
PREDS = mp.path(f"{STEP}.3_test_predictions.npz")
MEDMNIST = md.TASKS[:4]
ZEROSHOT = dict(mode="frozen", n_experts=4, rank=8, top_k=0, targets=("qkv",),
                use_text=True, route="token", backbone="biomedclip")


def find_runs(only):
    runs = []
    for path in sorted(glob.glob(mp.path("09.2_model_*.pt"))):
        run = os.path.basename(path)[len("09.2_model_"):-len(".pt")]
        if run.startswith("smoke_") or (only and only not in run):
            continue
        runs.append(run)
    return runs


def config(args):
    return dict(mode=args["mode"], n_experts=args["experts"], rank=args["rank"],
                top_k=args["top_k"], targets=tuple(args["targets"].split(",")),
                use_text=not args["no_text"], route=args.get("route", "token"),
                backbone=args.get("backbone", "biomedclip"))


def load_into(model, state):
    names = {n for n, p in model.named_parameters() if p.requires_grad}
    missing, extra = names - set(state), set(state) - names
    assert not missing and not extra, (
        f"checkpoint does not match the model (missing {sorted(missing)[:3]}, "
        f"extra {sorted(extra)[:3]})")
    model.load_state_dict(state, strict=False)


def score(model, workers):
    res = mt.evaluate(model, "test", workers=workers, keep_predictions=True)
    row = {}
    for task, v in res.items():
        row[f"{task}_acc"], row[f"{task}_f1"] = round(v["acc"], 4), round(v["f1"], 4)
    row["mean_acc"] = round(float(np.mean([v["acc"] for v in res.values()])), 4)
    row["mean_f1"] = round(float(np.mean([v["f1"] for v in res.values()])), 4)
    row["medmnist_f1"] = round(float(np.mean([res[t]["f1"] for t in MEDMNIST])), 4)
    return row, res


def last_val_f1(run):
    path = mp.path(f"09.1_log_{run}.csv")
    return float(pd.read_csv(path)["mean_f1"].iloc[-1]) if os.path.exists(path) else np.nan


def safe_write_csv(df, path):
    df.to_csv(path + ".tmp", index=False)
    os.replace(path + ".tmp", path)


def safe_write_npz(arrays, path):
    with open(path + ".tmp", "wb") as f:
        np.savez_compressed(f, **arrays)
    os.replace(path + ".tmp", path)


def summarise(df):
    metrics = ["mean_f1", "medmnist_f1", "mean_acc"] + [f"{t}_f1" for t in md.TASKS]
    g = df.groupby(["setup", "checkpoint"])
    out = g.size().rename("seeds").to_frame()
    for m in metrics:
        out[f"{m}_mean"] = g[m].mean().round(4)
        out[f"{m}_sd"] = g[m].std(ddof=1).round(4)
    return out.reset_index().sort_values(["checkpoint", "mean_f1_mean"], ascending=[True, False])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--only", default="", help="only runs whose name contains this text")
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()

    rows = pd.read_csv(RESULTS).to_dict("records") if os.path.exists(RESULTS) else []
    done = {(r["run"], r["checkpoint"]) for r in rows}
    preds = dict(np.load(PREDS)) if os.path.exists(PREDS) else {}

    runs = find_runs(a.only)
    jobs = [] if ("zeroshot", "none") in done else [("zeroshot", None)]
    for run in runs:
        ck = torch.load(mp.path(f"09.2_model_{run}.pt"), map_location="cpu",
                        weights_only=False)
        jobs.append((run, ck["args"]))
    jobs.sort(key=lambda j: (j[1] is not None, str(config(j[1])) if j[1] else ""))
    todo = sum(1 for run, args in jobs for c in (("none",) if args is None else ("best", "last"))
               if (run, c) not in done)
    print(f"{len(runs)} trained runs found, {todo} checkpoints to score on the test split "
          f"({len(done)} already done)")

    model, model_key, start = None, None, time.time()
    for run, args in jobs:
        cfg = ZEROSHOT if args is None else config(args)
        checkpoints = ["none"] if args is None else ["best", "last"]
        if all((run, c) in done for c in checkpoints):
            continue
        key = str(cfg)
        if key != model_key or args is None:
            model = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            model = mm.MedMoLE(head_init="text", **cfg).to(mt.DEVICE)
            model_key = None if args is None else key

        for c in checkpoints:
            if (run, c) in done:
                continue
            info = dict(run=run, setup=re.sub(r"_s\d+$", "", run),
                        seed=-1 if args is None else args["seed"], checkpoint=c)
            if c == "best":
                ck = torch.load(mp.path(f"09.2_model_{run}.pt"), map_location="cpu",
                                weights_only=False)
                load_into(model, ck["state"])
                info["epoch"] = ck["epoch"]
                info["val_mean_f1"] = round(float(np.mean([v["f1"] for v in ck["val"].values()])), 4)
            elif c == "last":
                ck = torch.load(mp.path(f"09.2_last_{run}.pt"), map_location="cpu",
                                weights_only=False)
                if not ck.get("finished"):
                    print(f"  warning: {run} did not finish training; its last epoch is {ck['epoch']}")
                load_into(model, ck["state"])
                info["epoch"] = ck["epoch"]
                info["val_mean_f1"] = round(last_val_f1(run), 4)
            else:
                info["epoch"], info["val_mean_f1"] = 0, np.nan

            t0 = time.time()
            row, res = score(model, a.workers)
            rows.append({**info, **row})
            for task, v in res.items():
                preds[f"{run}__{c}__{task}"] = v["pred"].astype(np.int16)
                preds.setdefault(f"true__{task}", v["true"].astype(np.int16))
            safe_write_csv(pd.DataFrame(rows), RESULTS)
            safe_write_npz(preds, PREDS)
            done.add((run, c))
            print(f"  {run:32s} {c:5s} epoch {info['epoch']:2d}  test mean F1 {row['mean_f1']:.4f}  "
                  f"MedMNIST F1 {row['medmnist_f1']:.4f}  PAD F1 {row['pad_ufes20_f1']:.4f}  "
                  f"({time.time() - t0:.0f} s)")

    df = pd.DataFrame(rows)
    summary = summarise(df)
    safe_write_csv(summary, SUMMARY)

    print(f"\nfinished in {(time.time() - start) / 60:.0f} min. Test macro-F1, mean ± spread over seeds:")
    for c in ("best", "last", "none"):
        part = summary[summary["checkpoint"] == c]
        if not len(part):
            continue
        print(f"\n  checkpoint: {c}")
        print(f"  {'setup':28s} {'seeds':>5s}  {'mean of 5':>15s}  {'MedMNIST (4)':>15s}  {'PAD':>15s}")
        for _, r in part.iterrows():
            cell = lambda m: f"{r[m + '_mean']:.3f}" + ("" if pd.isna(r[m + "_sd"]) else f" ± {r[m + '_sd']:.3f}")
            print(f"  {r['setup']:28s} {int(r['seeds']):5d}  {cell('mean_f1'):>15s}  "
                  f"{cell('medmnist_f1'):>15s}  {cell('pad_ufes20_f1'):>15s}")
    print(f"\nsaved {os.path.basename(RESULTS)}, {os.path.basename(SUMMARY)} and {os.path.basename(PREDS)}")


if __name__ == "__main__":
    main()
