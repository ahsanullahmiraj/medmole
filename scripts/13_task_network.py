"""Step 13: Compare how the router treats the tasks and export the result as a network for Gephi."""

import glob
import os
from itertools import combinations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

import medmole_paths as mp

STEP = "13"
TASKS = ["bloodmnist", "dermamnist", "organamnist", "pathmnist", "pad_ufes20"]
SHORT = {"bloodmnist": "Blood", "dermamnist": "Derma", "organamnist": "Organ",
         "pathmnist": "Path", "pad_ufes20": "PAD"}
MODALITY = {"bloodmnist": "microscopy", "dermamnist": "dermatoscopy", "organamnist": "CT",
            "pathmnist": "histology", "pad_ufes20": "smartphone photo + note"}
TRAIN_IMAGES = {"bloodmnist": 11959, "dermamnist": 7007, "organamnist": 34561,
                "pathmnist": 89996, "pad_ufes20": 1608}
V2B, V1 = "mole_e4_r8_routeimage_b0", "mole_e4_r8"
PEAK_MIN_SHARE = 0.30
BLUE, BLUE_LIGHT, NOTEBOOK = "#2a78d6", "#86b6ef", "#d4d3cf"
INK2, GRID = "#52514e", "#c3c2b7"


def runs_of(stem):
    out = []
    for f in sorted(glob.glob(mp.path(f"10.1_router_usage_{stem}_s*.csv"))):
        run = os.path.basename(f)[len("10.1_router_usage_"):-4]
        if run.rsplit("_s", 1)[0] == stem:
            out.append(run)
    return out


def shares(run):
    d = pd.read_csv(mp.path(f"10.1_router_usage_{run}.csv"))
    cols = [c for c in d.columns if c.startswith("notebook_")]
    layers = sorted(d["layer"].unique())
    return np.stack([d[d["task"] == t].set_index("layer").loc[layers, cols].to_numpy() for t in TASKS])


def similarity(runs):
    sims = []
    for run in runs:
        s = shares(run)
        m = np.zeros((len(TASKS), len(TASKS)))
        for i, j in combinations(range(len(TASKS)), 2):
            tv = 0.5 * np.abs(s[i] - s[j]).sum(axis=1)
            m[i, j] = m[j, i] = 1 - tv.mean()
        np.fill_diagonal(m, 1)
        sims.append(m)
    return np.mean(sims, axis=0)


def test_f1():
    f = mp.path("11.1_test_results.csv")
    if not os.path.exists(f):
        return {}
    d = pd.read_csv(f)
    d = d[(d["checkpoint"] == "last") & d["run"].str.match(rf"^{V2B}_s\d+$")]
    return {t: round(float(d[f"{t}_f1"].mean()), 4) for t in TASKS} if len(d) else {}


def similarity_table(sim_v2b, sim_v1):
    rows = []
    for name, m in [("MedMoLE v2b", sim_v2b), ("MedMoLE v1", sim_v1)]:
        if m is None:
            continue
        for i, j in combinations(range(len(TASKS)), 2):
            rows.append(dict(setup=name, task_a=SHORT[TASKS[i]], task_b=SHORT[TASKS[j]],
                             similarity=round(float(m[i, j]), 4)))
    return pd.DataFrame(rows)


def task_network(sim_v2b, sim_v1):
    g = nx.Graph()
    f1 = test_f1()
    for t in TASKS:
        g.add_node(SHORT[t], label=SHORT[t], modality=MODALITY[t], train_images=TRAIN_IMAGES[t],
                   **({"test_f1": f1[t]} if t in f1 else {}))
    pairs = list(combinations(range(len(TASKS)), 2))
    mean_sim = np.mean([sim_v2b[i, j] for i, j in pairs])
    for i, j in pairs:
        attrs = dict(weight=round(float(sim_v2b[i, j]), 4),
                     excess=round(float(sim_v2b[i, j] - mean_sim), 4))
        if sim_v1 is not None:
            attrs["weight_v1"] = round(float(sim_v1[i, j]), 4)
        g.add_edge(SHORT[TASKS[i]], SHORT[TASKS[j]], **attrs)
    strong = nx.Graph()
    strong.add_nodes_from(g.nodes)
    strong.add_weighted_edges_from((u, v, d["excess"]) for u, v, d in g.edges(data=True) if d["excess"] > 0)
    groups = nx.community.greedy_modularity_communities(strong, weight="weight")
    for k, group in enumerate(sorted(groups, key=lambda c: (-len(c), sorted(c)))):
        for n in group:
            g.nodes[n]["community"] = k
    return g, groups, mean_sim


def peak_network():
    g = nx.Graph()
    for t in TASKS:
        g.add_node(SHORT[t], kind="task")
    found = []
    for run in runs_of(V2B):
        spec = pd.read_csv(mp.path(f"10.3_router_specialisation_{run}.csv"))
        layer = int(spec.loc[spec["score"].idxmax(), "layer"])
        score = float(spec["score"].max())
        seed = int(run.rsplit("_s", 1)[1])
        s = shares(run)[:, layer - 1, :]
        for e in range(s.shape[1]):
            node = f"s{seed}-L{layer}-N{e + 1}"
            g.add_node(node, kind="notebook", seed=seed, layer=layer, score=score, number=e + 1)
            for i, t in enumerate(TASKS):
                if s[i, e] >= PEAK_MIN_SHARE:
                    g.add_edge(SHORT[t], node, weight=float(s[i, e]))
        found.append((seed, layer, score))
    return g, found


def skin_tasks_share_notebook(peak):
    seeds = sorted({d["seed"] for _, d in peak.nodes(data=True) if d["kind"] == "notebook"})
    for s in seeds:
        books = lambda t: {n for n in peak[t] if peak.nodes[n]["seed"] == s}
        if not books("Derma") & books("PAD"):
            return False
    return bool(seeds)


def draw_peak(peak):
    tasks = [SHORT[t] for t in TASKS]
    books = [n for n, d in peak.nodes(data=True) if d["kind"] == "notebook"]
    seeds = sorted({peak.nodes[b]["seed"] for b in books})
    pos, y, groups = {}, 0.0, []
    for s in seeds:
        mine = [b for b in books if peak.nodes[b]["seed"] == s]
        for b in mine:
            pos[b] = (1.0, y)
            y -= 1
        d = peak.nodes[mine[0]]
        groups.append((s, d["layer"], d["score"], pos[mine[0]][1], pos[mine[-1]][1]))
        y -= 0.9
    span = -(y + 0.9)
    for i, t in enumerate(tasks):
        pos[t] = (0.0, -i * span / (len(tasks) - 1))

    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    nx.draw_networkx_edges(peak, pos, width=[4.5 * peak.edges[e]["weight"] for e in peak.edges],
                           edge_color=BLUE_LIGHT, ax=ax)
    nx.draw_networkx_nodes(peak, pos, nodelist=tasks, node_size=1000, node_color=BLUE, ax=ax)
    nx.draw_networkx_nodes(peak, pos, nodelist=books, node_size=170, node_color=NOTEBOOK, ax=ax)
    for t in tasks:
        ax.text(*pos[t], t, ha="center", va="center", fontsize=8.5, color="white", weight="bold")
    for b in books:
        ax.text(pos[b][0] + 0.07, pos[b][1], f"E{peak.nodes[b]['number']}", ha="left",
                va="center", fontsize=7, color=INK2)
    for s, layer, score, top, bottom in groups:
        ax.plot([1.25, 1.25], [top + 0.2, bottom - 0.2], color=GRID, linewidth=1)
        ax.text(1.31, (top + bottom) / 2, f"seed {s}\nlayer {layer}\n(score {score:.2f})",
                ha="left", va="center", fontsize=7, color=INK2, linespacing=1.3)
    ax.set_xlim(-0.3, 1.75)
    ax.set_ylim(-span - 1.3, 1.3)
    ax.axis("off")

    title = ("In every seed's peak layer, Derma and PAD rely on the same expert"
             if skin_tasks_share_notebook(peak)
             else "Experts each task relies on in the router's peak layer")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.86, bottom=0.02)
    fig.text(0.02, 0.985, title, fontsize=9.5, ha="left", va="top", weight="bold")
    fig.text(0.02, 0.935, f"Link: the task gives that expert ≥ {PEAK_MIN_SHARE:.0%} of its "
             "router weight (even split = 25%); line width = share.\nExpert numbers are "
             "arbitrary per seed, so each seed has its own four.", fontsize=7.5, ha="left",
             va="top", color=INK2, linespacing=1.35)
    for ext in ("png", "pdf"):
        fig.savefig(mp.path(f"{STEP}.3_task_notebook_peak.{ext}"), bbox_inches="tight",
                    facecolor="white", dpi=300)
    plt.close(fig)
    return title


def main():
    v2b, v1 = runs_of(V2B), runs_of(V1)
    if not v2b:
        raise SystemExit(f"no 10.1_router_usage_{V2B}_s*.csv files found; run step 10 first")
    print(f"MedMoLE v2b runs: {v2b}\nMedMoLE v1 runs:  {v1}")
    sim_v2b = similarity(v2b)
    sim_v1 = similarity(v1) if v1 else None

    table = similarity_table(sim_v2b, sim_v1)
    table.to_csv(mp.path(f"{STEP}.1_task_similarity.csv"), index=False)
    g, groups, mean_sim = task_network(sim_v2b, sim_v1)
    nx.write_graphml(g, mp.path(f"{STEP}.2_task_network.graphml"))
    peak, found = peak_network()
    title = draw_peak(peak)

    print("\nhow alike the router treats each pair of tasks (1 = same routing):")
    piv = table.pivot_table(index=["task_a", "task_b"], columns="setup", values="similarity")
    print(piv.sort_values("MedMoLE v2b", ascending=False).to_string())
    print(f"\nMedMoLE v2b mean pair similarity: {mean_sim:.3f}")
    print("communities (on the pairs above that mean):",
          " | ".join(", ".join(sorted(c)) for c in sorted(groups, key=lambda c: -len(c))))
    for seed, layer, score in found:
        print(f"peak layer, seed {seed}: layer {layer} (score {score:.2f})")
    print(f"figure 13.3 title: {title}")
    print(f"\nsaved {STEP}.1_task_similarity.csv, {STEP}.2_task_network.graphml and "
          f"{STEP}.3_task_notebook_peak.png/.pdf")


if __name__ == "__main__":
    main()
