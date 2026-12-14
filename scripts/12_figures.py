"""Step 12: Draw the result figures and write the results tables."""

import argparse
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import f1_score

import medmole_paths as mp

STEP = "12"
TASKS = ["bloodmnist", "dermamnist", "organamnist", "pathmnist", "pad_ufes20"]
TASK_NAMES = {"bloodmnist": "BloodMNIST", "dermamnist": "DermaMNIST", "organamnist": "OrganAMNIST",
              "pathmnist": "PathMNIST", "pad_ufes20": "PAD-UFES-20"}
SHORT = {"bloodmnist": "Blood", "dermamnist": "Derma", "organamnist": "Organ",
         "pathmnist": "Path", "pad_ufes20": "PAD"}
CLASSES = {
    "bloodmnist": ["basophil", "eosinophil", "erythroblast", "imm. granul.", "lymphocyte",
                   "monocyte", "neutrophil", "platelet"],
    "dermamnist": ["AKIEC", "BCC", "BKL", "DF", "MEL", "NV", "VASC"],
    "organamnist": ["bladder", "femur-L", "femur-R", "heart", "kidney-L", "kidney-R", "liver",
                    "lung-L", "lung-R", "pancreas", "spleen"],
    "pathmnist": ["ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM"],
    "pad_ufes20": ["ACK", "BCC", "MEL", "NEV", "SCC", "SEK"],
}
SETUPS = {
    "frozen": "Frozen backbone",
    "lora_r8": "LoRA r8 (shared)",
    "lora_r32": "LoRA r32 (shared)",
    "lora_per_task_r8": "LoRA per task",
    "mole_avg_e4_r8": "4 LoRAs, uniform mix",
    "mole_e4_r8": "MedMoLE v1",
    "mole_e4_r8_imgonly": "MedMoLE v1, no notes",
    "mole_e4_r8_b0": "MedMoLE v2a",
    "mole_e4_r8_routeimage_b0": "MedMoLE v2b",
}
ABLATIONS = {
    "frozen": "Frozen BiomedCLIP",
    "mole_e4_r8_routeimage_b0": "MedMoLE v2b, BiomedCLIP, text heads",
    "mole_e4_r8_routeimage_b0_randhead": "MedMoLE v2b, BiomedCLIP, random heads",
    "frozen_imnet_randhead": "Frozen ImageNet ViT",
    "mole_e4_r8_routeimage_b0_imnet_randhead": "MedMoLE v2b, ImageNet ViT",
}
IMNET = "mole_e4_r8_routeimage_b0_imnet_randhead"
RANDHEAD = "mole_e4_r8_routeimage_b0_randhead"
ABLATION_COLORS = {"frozen": "#52514e", "mole_e4_r8_routeimage_b0": "#2a78d6",
                   RANDHEAD: "#86b6ef", "frozen_imnet_randhead": "#a9a8a2", IMNET: "#eb6834"}
FINAL = "mole_e4_r8_routeimage_b0"
V1 = "mole_e4_r8"
TRAINABLE = {"frozen": "0.02 M", "lora_r8": "0.32 M", "lora_r32": "1.20 M",
             "lora_per_task_r8": "1.50 M", "mole_avg_e4_r8": "1.20 M", "mole_e4_r8": "1.24 M",
             "mole_e4_r8_imgonly": "1.24 M", "mole_e4_r8_b0": "1.24 M",
             "mole_e4_r8_routeimage_b0": "1.24 M", "mole_e4_r8_routeimage_b0_randhead": "1.24 M",
             "frozen_imnet_randhead": "0.03 M", "mole_e4_r8_routeimage_b0_imnet_randhead": "1.25 M"}

BLUE, BLUE_LIGHT = "#2a78d6", "#86b6ef"
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
GREY_DARK, GREY, GREY_LIGHT = "#52514e", "#a9a8a2", "#d4d3cf"
SEQ = LinearSegmentedColormap.from_list("seq", ["#fcfcfb", "#cde2fb", "#86b6ef", "#3987e5",
                                                "#1c5cab", "#0d366b"])

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.dpi": 220, "figure.dpi": 110,
})


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(mp.path(f"{name}.{ext}"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  saved {name}.pdf / .png")


def setup_of(run):
    return run.rsplit("_s", 1)[0]


def color_of(setup):
    if setup == FINAL:
        return BLUE
    if setup.startswith("mole_e4_r8") and setup != "mole_e4_r8_b0":
        return BLUE_LIGHT
    return GREY_DARK if setup == "frozen" else GREY


def unrounded(rows):
    rows = rows.copy()
    predictions = np.load(mp.path("11.3_test_predictions.npz"))
    for i, r in rows.iterrows():
        f1, acc = [], []
        for t in TASKS:
            true = predictions[f"true__{t}"]
            answer = predictions[f"{r['run']}__{r['checkpoint']}__{t}"]
            f1.append(f1_score(true, answer, average="macro", zero_division=0))
            acc.append(np.mean(true == answer))
            rows.loc[i, [f"{t}_f1", f"{t}_acc"]] = f1[-1], acc[-1]
        rows.loc[i, ["mean_f1", "medmnist_f1", "mean_acc"]] = np.mean(f1), np.mean(f1[:4]), np.mean(acc)
    return rows


def test_results(checkpoint):
    df = pd.read_csv(mp.path("11.1_test_results.csv"))
    zs = unrounded(df[df["run"] == "zeroshot"])
    runs = unrounded(df[(df["checkpoint"] == checkpoint) & (df["run"] != "zeroshot")])
    runs["setup"] = runs["run"].map(setup_of)
    return zs, runs


def fmt(mean, sd):
    return f"{mean:.3f}" if np.isnan(sd) else f"{mean:.3f} ± {sd:.3f}"


def fig_boost(zs, runs, checkpoint):
    groups = TASKS + ["mean"]
    labels = [SHORT[t] for t in TASKS] + ["Mean of 5"]
    col = {t: f"{t}_f1" for t in TASKS} | {"mean": "mean_f1"}
    series = [("Zero-shot (no training)", zs, GREY_LIGHT),
              ("Frozen backbone", runs[runs["setup"] == "frozen"], GREY_DARK),
              ("MedMoLE v2b", runs[runs["setup"] == FINAL], BLUE)]
    series = [s for s in series if len(s[1])]
    fig, ax = plt.subplots(figsize=(7.0, 2.6))
    width = 0.8 / len(series)
    for i, (name, d, c) in enumerate(series):
        means = np.array([d[col[g]].mean() for g in groups])
        sds = np.array([d[col[g]].std(ddof=1) if len(d) > 1 else 0 for g in groups])
        x = np.arange(len(groups)) + (i - (len(series) - 1) / 2) * width
        ax.bar(x, means, width * 0.92, color=c, label=name, zorder=2)
        if len(d) > 1:
            ax.errorbar(x, means, yerr=sds, fmt="none", ecolor=INK, elinewidth=0.7, capsize=1.5, zorder=3)
        ax.text(x[-1], means[-1] + 0.03, f"{means[-1]:.2f}", ha="center", fontsize=7, color=INK)
    ax.set_xticks(np.arange(len(groups)), labels)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel(f"test macro-F1 ({checkpoint} checkpoint)")
    ax.yaxis.grid(True, color=GRID, linewidth=0.6, zorder=0)
    ax.axvline(len(groups) - 1.5, color=AXIS, linewidth=0.8)
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.16))
    ax.set_title("Training the MoE lifts all four MedMNIST tasks well above the frozen model; PAD barely moves",
                 loc="left", pad=22, fontsize=9, fontweight="bold")
    save(fig, f"{STEP}.1_boost")


def fig_setups(runs, checkpoint):
    runs = runs.assign(medmnist=runs["medmnist_f1"], pad=runs["pad_ufes20_f1"])
    order = (runs.groupby("setup")["medmnist"].mean().sort_values(ascending=True).index.tolist())
    order = [s for s in order if s in SETUPS]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 0.32 * len(order) + 0.9), sharey=True,
                             gridspec_kw={"wspace": 0.08})
    for ax, metric, title in [(axes[0], "medmnist", "MedMNIST, mean macro-F1 of 4 tasks"),
                              (axes[1], "pad", "PAD-UFES-20, macro-F1")]:
        g = runs.groupby("setup")[metric]
        sd = g.std(ddof=1).fillna(0)
        lo = min(runs[metric].min(), (g.mean() - sd).min())
        hi = max(runs[metric].max(), (g.mean() + sd).max())
        span = hi - lo
        pad = 0.02 * span
        for y, s in enumerate(order):
            v = runs.loc[runs["setup"] == s, metric].to_numpy()
            c = color_of(s)
            ax.scatter(v, np.full(len(v), y), s=9, facecolor="white", edgecolor=c, linewidth=0.8, zorder=3)
            m = v.mean()
            if len(v) > 1:
                sd = v.std(ddof=1)
                ax.plot([m - sd, m + sd], [y, y], color=c, linewidth=1.6, solid_capstyle="round", zorder=2)
                ax.scatter([m], [y], s=34, color=c, zorder=4)
                ax.text(max(v.max(), m + sd) + pad, y, f"{m:.3f}", va="center", fontsize=7, color=INK2)
            else:
                ax.text(m + pad, y, f"{m:.3f} (1 seed)", va="center", fontsize=7, color=MUTED)
        ax.set_title(title, loc="left", fontsize=8.5, color=INK)
        ax.xaxis.grid(True, color=GRID, linewidth=0.6, zorder=0)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.set_xlim(lo - 0.05 * span, hi + 0.32 * span)
    axes[0].set_yticks(range(len(order)), [SETUPS[s] for s in order])
    axes[0].set_ylim(-0.6, len(order) - 0.4)
    fig.suptitle(f"Test split, {checkpoint} checkpoint: dot = mean over seeds, bar = ±1 SD, "
                 "circles = single seeds", x=0.125, ha="left", fontsize=7.5, color=INK2, y=1.0)
    save(fig, f"{STEP}.2_setups")


def fig_learning_curves():
    logs = {}
    for f in glob.glob(mp.path("09.1_log_*.csv")):
        run = os.path.basename(f)[len("09.1_log_"):-4]
        if run.startswith("smoke_"):
            continue
        logs.setdefault(setup_of(run), []).append(pd.read_csv(f))
    keep = {s: v for s, v in logs.items() if s in SETUPS and len(v) >= 2}
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5), gridspec_kw={"wspace": 0.4})
    for ax, metric, title in [(axes[0], "mean_f1", "Mean val macro-F1 of 5 tasks"),
                              (axes[1], "pad_ufes20_f1", "PAD-UFES-20 val macro-F1")]:
        others_labelled, ends = False, []
        for s, dfs in sorted(keep.items(), key=lambda kv: (kv[0] == FINAL, kv[0] == "frozen")):
            n = min(len(d) for d in dfs)
            arr = np.stack([d[metric].to_numpy()[:n] for d in dfs])
            ep = np.arange(1, n + 1)
            if s == FINAL:
                ax.fill_between(ep, arr.min(0), arr.max(0), color=BLUE, alpha=0.15, linewidth=0)
                ax.plot(ep, arr.mean(0), color=BLUE, linewidth=2, zorder=4)
                ends.append([arr.mean(0)[-1], "MedMoLE v2b", INK])
            elif s == "frozen":
                ax.plot(ep, arr.mean(0), color=GREY_DARK, linewidth=1.6, zorder=3)
                ends.append([arr.mean(0)[-1], "Frozen", INK2])
            else:
                ax.plot(ep, arr.mean(0), color=GREY_LIGHT, linewidth=1, zorder=2,
                        label=None if others_labelled else "other trained setups")
                others_labelled = True
        y0, y1 = ax.get_ylim()
        gap = 0.07 * (y1 - y0)
        if len(ends) == 2 and abs(ends[0][0] - ends[1][0]) < gap:
            lo_i = 0 if ends[0][0] <= ends[1][0] else 1
            mid = (ends[0][0] + ends[1][0]) / 2
            ends[lo_i][0], ends[1 - lo_i][0] = mid - gap / 2, mid + gap / 2
        for yv, text, c in ends:
            ax.text(30.6, yv, text, color=c, fontsize=7, va="center")
        ax.set_title(title, loc="left", fontsize=8.5)
        ax.set_xlabel("epoch")
        ax.set_xlim(1, 30)
        ax.yaxis.grid(True, color=GRID, linewidth=0.6)
        ax.legend(frameon=False, loc="lower right")
    fig.suptitle("Lines = mean over 3 seeds; blue band = range of the 3 MedMoLE v2b seeds",
                 x=0.125, ha="left", fontsize=7.5, color=INK2, y=1.02)
    save(fig, f"{STEP}.3_learning_curves")


def fig_confusion(checkpoint, setup=FINAL):
    pred_file = mp.path("11.3_test_predictions.npz")
    if not os.path.exists(pred_file):
        print("  skipped 12.4: 11.3_test_predictions.npz not found")
        return
    z = np.load(pred_file)
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 5.2), gridspec_kw={"wspace": 0.45, "hspace": 0.55})
    used = 0
    for ax, task in zip(axes.flat, TASKS):
        keys = [k for k in z.files if k.startswith(f"{setup}_s") and k.endswith(f"__{checkpoint}__{task}")
                and setup_of(k.split("__")[0]) == setup]
        if not keys:
            ax.axis("off")
            continue
        n = len(CLASSES[task])
        cm = np.zeros((n, n))
        for k in keys:
            np.add.at(cm, (z[f"true__{task}"], z[k]), 1)
        rec = cm / cm.sum(1, keepdims=True).clip(min=1)
        ax.imshow(rec, cmap=SEQ, vmin=0, vmax=1)
        for i in range(n):
            for j in range(n):
                if rec[i, j] >= 0.05:
                    ax.text(j, i, f"{100 * rec[i, j]:.0f}", ha="center", va="center",
                            fontsize=5.5 if n > 8 else 6.5, color="white" if rec[i, j] > 0.55 else INK)
        names = CLASSES[task]
        ax.set_xticks(range(n), names, rotation=90, fontsize=6)
        ax.set_yticks(range(n), names, fontsize=6)
        ax.set_xlabel("predicted", fontsize=7)
        ax.set_ylabel("true", fontsize=7)
        ax.set_title(f"{TASK_NAMES[task]}  (n = {int(cm.sum() / len(keys))} per seed)", loc="left", fontsize=8)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)
        used = len(keys)
    last = axes.flat[-1]
    last.axis("off")
    last.text(0, 0.6, f"{SETUPS.get(setup, setup)}, test split,\n{checkpoint} checkpoint, "
                      f"{used} seeds pooled.\n\nEach row shows where the images of\none true class went "
                      "(% of that row).\nThe diagonal is the recall per class.\nCells under 5% are left blank.",
              fontsize=7.5, color=INK2, va="top")
    save(fig, f"{STEP}.4_confusion")


def router_files(stem):
    out = {}
    for f in sorted(glob.glob(mp.path(f"10.3_router_specialisation_{stem}_s*.csv"))):
        run = os.path.basename(f)[len("10.3_router_specialisation_"):-4]
        if setup_of(run) == stem:
            out[run] = f
    return out


def fig_router_layers():
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    drawn = False
    for stem, c, name, lw in [(V1, GREY, "MedMoLE v1 (per token, balance loss)", 1.2),
                              (FINAL, BLUE, "MedMoLE v2b (per image, no balance loss)", 1.8)]:
        for i, (run, f) in enumerate(router_files(stem).items()):
            d = pd.read_csv(f)
            ax.plot(d["layer"], d["score"], color=c, linewidth=lw, marker="o", markersize=2.5,
                    label=name if i == 0 else None)
            drawn = True
    if not drawn:
        plt.close(fig)
        print("  skipped 12.5: no 10.3_router_specialisation files for MedMoLE v1 or v2b")
        return
    ax.set_xticks(range(1, 13))
    ax.set_xlabel("transformer layer")
    ax.set_ylabel("specialisation score (0–1)")
    ax.set_ylim(0, None)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.legend(frameon=False, loc="upper left", fontsize=6.5)
    ax.set_title("One line per seed; 1 = each task has its own experts", loc="left", fontsize=7.5, color=INK2)
    save(fig, f"{STEP}.5_router_layers")


def fig_router_peak():
    runs = router_files(FINAL)
    if not runs:
        print("  skipped 12.6: no router files for MedMoLE v2b")
        return
    fig, axes = plt.subplots(1, len(runs), figsize=(2.35 * len(runs), 2.3), squeeze=False, sharey=True,
                             gridspec_kw={"wspace": 0.08})
    for ax, (run, f) in zip(axes[0], runs.items()):
        spec = pd.read_csv(f)
        layer = int(spec.loc[spec["score"].idxmax(), "layer"])
        score = float(spec["score"].max())
        use = pd.read_csv(mp.path(f"10.1_router_usage_{run}.csv"))
        use = use[use["layer"] == layer].set_index("task").loc[TASKS]
        mat = use[[c for c in use.columns if c.startswith("notebook_")]].to_numpy()
        ax.imshow(mat, cmap=SEQ, vmin=0, vmax=1, aspect="auto")
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                        color="white" if mat[i, j] > 0.55 else INK)
        ax.set_xticks(range(mat.shape[1]), [f"E{j + 1}" for j in range(mat.shape[1])])
        ax.set_yticks(range(len(TASKS)), [SHORT[t] for t in TASKS])
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(f"seed {run.rsplit('_s', 1)[1]} · layer {layer} · score {score:.2f}",
                     loc="left", fontsize=8)
    fig.suptitle("MedMoLE v2b, most specialised layer per seed: share of each expert per task "
                 "(expert numbers are arbitrary across seeds)", x=0.02, ha="left", fontsize=7.5,
                 color=INK2, y=1.04)
    save(fig, f"{STEP}.6_router_peak")


def results_table(runs, runs_best, zs, checkpoint):
    rows = []
    def add(name, d, best=None, params=""):
        r = dict(setup=name, trainable=params, seeds=len(d))
        for key, col in [("mean_f1", "mean_f1"), ("medmnist_f1", "medmnist_f1")] + \
                        [(f"{t}_f1", f"{t}_f1") for t in TASKS]:
            r[key] = fmt(d[col].mean(), d[col].std(ddof=1) if len(d) > 1 else np.nan)
        r["mean_acc"] = fmt(d["mean_acc"].mean(), d["mean_acc"].std(ddof=1) if len(d) > 1 else np.nan)
        if best is not None and len(best):
            r["mean_f1_best_ckpt"] = fmt(best["mean_f1"].mean(),
                                         best["mean_f1"].std(ddof=1) if len(best) > 1 else np.nan)
        rows.append(r)
    if len(zs):
        add("Zero-shot (no training)", zs, params="0")
    for s in SETUPS:
        if s in set(runs["setup"]):
            add(SETUPS[s], runs[runs["setup"] == s], runs_best[runs_best["setup"] == s], TRAINABLE.get(s, ""))
    df = pd.DataFrame(rows)
    df.to_csv(mp.path(f"{STEP}.7_results_table.csv"), index=False)

    def tex(v):
        return "$" + str(v).replace("±", "\\pm") + "$" if v not in ("", None) and v == v else "--"
    cols = ["mean_f1", "medmnist_f1"] + [f"{t}_f1" for t in TASKS]
    head = ["Setup", "Params", "Mean (5)", "MedMNIST (4)"] + [SHORT[t] for t in TASKS]
    lines = ["% generated by 12_figures.py; needs \\usepackage{booktabs}",
             "\\begin{table*}[t]", "\\centering", "\\small",
             f"\\caption{{Test macro-F1 ({checkpoint} checkpoint), mean $\\pm$ SD over seeds "
             "(one seed where no SD is shown).}", "\\label{tab:main-results}",
             "\\begin{tabular}{ll" + "c" * len(cols) + "}", "\\toprule",
             " & ".join(head) + " \\\\", "\\midrule"]
    for _, r in df.iterrows():
        lines.append(" & ".join([r["setup"], str(r["trainable"])] + [tex(r[c]) for c in cols]) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    with open(mp.path(f"{STEP}.7_results_table.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"  saved {STEP}.7_results_table.csv / .tex")


def ablation_title(runs, have):
    mean = lambda s: runs.loc[runs["setup"] == s, "mean_f1"].mean()
    sd = runs.loc[runs["setup"] == FINAL, "mean_f1"].std(ddof=1)
    parts = []
    if {"frozen", FINAL, "frozen_imnet_randhead", IMNET} <= set(have) and \
            mean("frozen_imnet_randhead") > mean("frozen") and mean(IMNET) > mean(FINAL):
        parts.append("A general ImageNet ViT beats BiomedCLIP as the backbone, frozen and with MedMoLE")
    if {FINAL, RANDHEAD} <= set(have) and abs(mean(FINAL) - mean(RANDHEAD)) <= sd:
        parts.append("initialising the task heads from text embeddings makes no difference after training")
    if not parts:
        return "Ablation: the backbone's pretraining and how the task heads are initialised"
    return ";\n".join(parts)


def fig_ablation(runs, checkpoint):
    have = [s for s in ABLATIONS if s in set(runs["setup"])]
    extra = [s for s in have if s not in ("frozen", FINAL)]
    if not extra:
        print("  skipped 12.9: the extra ablation runs are not in 11.1_test_results.csv yet")
        return
    groups = TASKS + ["medmnist", "mean"]
    labels = [SHORT[t] for t in TASKS] + ["MedMNIST (4)", "Mean of 5"]
    col = {t: f"{t}_f1" for t in TASKS} | {"medmnist": "medmnist_f1", "mean": "mean_f1"}
    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    width = 0.84 / len(have)
    for i, s in enumerate(have):
        d = runs[runs["setup"] == s]
        means = np.array([d[col[g]].mean() for g in groups])
        x = np.arange(len(groups)) + (i - (len(have) - 1) / 2) * width
        c = ABLATION_COLORS[s]
        seeds = len(d)
        ax.bar(x, means, width * 0.92, color=c, zorder=2,
               label=f"{ABLATIONS[s]}" + ("" if seeds > 1 else " · 1 seed"))
        if seeds > 1:
            ax.errorbar(x, means, yerr=[d[col[g]].std(ddof=1) for g in groups], fmt="none",
                        ecolor=INK, elinewidth=0.7, capsize=1.5, zorder=3)
        ax.text(x[-1], means[-1] + 0.02, f"{means[-1]:.3f}", ha="center", fontsize=6, color=INK,
                rotation=90, va="bottom")
    ax.set_xticks(np.arange(len(groups)), labels)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel(f"test macro-F1 ({checkpoint} checkpoint)")
    ax.yaxis.grid(True, color=GRID, linewidth=0.6, zorder=0)
    ax.axvline(len(groups) - 2.5, color=AXIS, linewidth=0.8)
    fig.subplots_adjust(top=0.68)
    fig.text(0.02, 0.99, ablation_title(runs, have), ha="left", va="top", fontsize=9,
             fontweight="bold", linespacing=1.3)
    handles, names = ax.get_legend_handles_labels()
    fig.legend(handles, names, frameon=False, ncol=2, loc="upper left",
               bbox_to_anchor=(0.06, 0.875), fontsize=7, columnspacing=2.5)
    save(fig, f"{STEP}.9_ablation")

    rows = []
    for s in have:
        d = runs[runs["setup"] == s]
        r = dict(setup=ABLATIONS[s], trainable=TRAINABLE.get(s, ""), seeds=len(d))
        for g in groups:
            sd = d[col[g]].std(ddof=1) if len(d) > 1 else np.nan
            r[col[g]] = fmt(d[col[g]].mean(), sd)
        rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(mp.path(f"{STEP}.9_ablation_table.csv"), index=False)
    cols = [col[g] for g in groups]
    head = ["Setup", "Params", "Seeds"] + labels
    lines = ["% generated by 12_figures.py; needs \\usepackage{booktabs}",
             "\\begin{table*}[t]", "\\centering", "\\small",
             f"\\caption{{Ablation, test macro-F1 ({checkpoint} checkpoint). Single-seed rows have no SD.}}",
             "\\label{tab:ablation}", "\\begin{tabular}{lll" + "c" * len(cols) + "}", "\\toprule",
             " & ".join(head) + " \\\\", "\\midrule"]
    for _, r in df.iterrows():
        cells = ["$" + str(r[c]).replace("\u00b1", "\\pm") + "$" for c in cols]
        lines.append(" & ".join([r["setup"], str(r["trainable"]), str(r["seeds"])] + cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    with open(mp.path(f"{STEP}.9_ablation_table.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"  saved {STEP}.9_ablation_table.csv / .tex")


def fig_tsne(max_per_task=300, seed_run=0):
    import torch
    from sklearn.manifold import TSNE
    from torch.utils.data import DataLoader, Subset

    import medmole_data as md
    import medmole_model as mm
    import medmole_train as mt

    def vectors(run):
        ck = torch.load(mp.path(f"09.2_model_{run}.pt"), map_location="cpu", weights_only=False)
        a = ck["args"]
        model = mm.MedMoLE(mode=a["mode"], n_experts=a["experts"], rank=a["rank"], top_k=a["top_k"],
                           targets=tuple(a["targets"].split(",")), use_text=not a["no_text"],
                           route=a.get("route", "token"),
                           backbone=a.get("backbone", "biomedclip")).to(mt.DEVICE).eval()
        last = torch.load(mp.path(f"09.2_last_{run}.pt"), map_location="cpu", weights_only=False)
        model.load_state_dict(last["state"], strict=False)
        feats, task_ids = [], []
        rng = np.random.default_rng(0)
        with torch.no_grad():
            for k, task in enumerate(md.TASKS):
                data = md.TaskData(task, "test")
                idx = rng.choice(len(data), min(max_per_task, len(data)), replace=False)
                for x, _ in DataLoader(Subset(data, idx.tolist()), batch_size=128, num_workers=4):
                    x = x.to(mt.DEVICE)
                    model.ctx["task"] = torch.full((len(x),), k, device=mt.DEVICE)
                    model.ctx["usage"] = []
                    with torch.autocast(mt.DEVICE, dtype=mt.AMP_DTYPE):
                        f = model.visual(x).float()
                    feats.append(torch.nn.functional.normalize(f, dim=-1).cpu().numpy())
                    task_ids += [k] * len(x)
        return np.concatenate(feats), np.array(task_ids)

    pairs = [("Frozen backbone", f"frozen_s{seed_run}"), ("MedMoLE v2b", f"{FINAL}_s{seed_run}")]
    colors = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
    markers = ["o", "s", "^", "D", "v"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.3))
    for ax, (title, run) in zip(axes, pairs):
        if not os.path.exists(mp.path(f"09.2_last_{run}.pt")):
            ax.axis("off")
            continue
        X, t = vectors(run)
        Y = TSNE(n_components=2, perplexity=30, init="pca", random_state=0).fit_transform(X)
        for k, task in enumerate(TASKS):
            m = t == k
            ax.scatter(Y[m, 0], Y[m, 1], s=6, color=colors[k], marker=markers[k], linewidths=0,
                       alpha=0.8, label=SHORT[task])
        ax.set_title(f"{title} ({run})", loc="left", fontsize=8.5)
        ax.set_xticks([]), ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    axes[1].legend(frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5), markerscale=2)
    fig.suptitle(f"t-SNE of test image vectors, up to {max_per_task} images per task "
                 "(distances between far-apart clusters are not meaningful in t-SNE)",
                 x=0.02, ha="left", fontsize=7.5, color=INK2)
    save(fig, f"{STEP}.8_tsne")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="last", choices=["last", "best"])
    p.add_argument("--tsne", action="store_true", help="also draw the t-SNE map (needs the GPU)")
    a = p.parse_args()

    zs, runs = test_results(a.checkpoint)
    _, runs_best = test_results("best")
    print(f"test results: {runs['run'].nunique()} runs, {a.checkpoint} checkpoint")
    fig_boost(zs, runs, a.checkpoint)
    fig_setups(runs, a.checkpoint)
    fig_learning_curves()
    fig_confusion(a.checkpoint)
    fig_router_layers()
    fig_router_peak()
    results_table(runs, runs_best, zs, a.checkpoint)
    fig_ablation(runs, a.checkpoint)
    if a.tsne:
        fig_tsne()
    print("done")


if __name__ == "__main__":
    main()
