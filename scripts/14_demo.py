"""Step 14: Interactive demo that compares zero-shot, frozen and MedMoLE answers (Gradio)."""

import glob
import os
import sys

HUB_CACHE = os.environ.get("HF_HUB_CACHE") or os.path.join(
    os.environ.get("HF_HOME") or os.path.expanduser("~/.cache/huggingface"), "hub")
DOWNLOADS = ["models--microsoft--BiomedCLIP-*/snapshots/*/open_clip_pytorch_model.bin",
             "models--microsoft--BiomedNLP-BiomedBERT-*/snapshots/*/vocab.txt"]
DOWNLOADED = all(glob.glob(os.path.join(HUB_CACHE, f)) for f in DOWNLOADS)

if "--cpu" in sys.argv:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
if DOWNLOADED:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import argparse
import inspect
import math
import re
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torchvision.transforms.v2 as T
import matplotlib.ticker
from matplotlib.figure import Figure
from PIL import Image

import medmole_data as md
import medmole_paths as mp
import medmole_model as mm
import medmole_samples as ms

STEP = "14"
REFERENCE = mp.path(f"{STEP}.1_demo_router_reference.npz")
PREDS = ms.PREDS
TASKS = md.TASKS
PAD = ms.PAD
LOG100 = math.log(100)

TASK_LABEL = {"bloodmnist": "Blood cells (microscopy)",
              "dermamnist": "Skin spots (dermatoscope)",
              "organamnist": "Abdominal organs (CT)",
              "pathmnist": "Colon tissue (histology)",
              "pad_ufes20": "Skin spots (phone photo + patient notes)"}
SHORT = {"bloodmnist": "Blood", "dermamnist": "Derma", "organamnist": "Organ",
         "pathmnist": "Path", "pad_ufes20": "PAD"}
PAD_ABBR = ["ACK", "BCC", "MEL", "NEV", "SCC", "SEK"]
KINDS = ["any test image", "MedMoLE right, frozen wrong", "frozen right, MedMoLE wrong",
         "MedMoLE wrong"]
KIND_PHRASE = {KINDS[1]: "MedMoLE is right and the frozen model is wrong",
               KINDS[2]: "the frozen model is right and MedMoLE is wrong",
               KINDS[3]: "MedMoLE is wrong"}
YNU = ["yes", "no", "unknown"]
REGIONS = ["abdomen", "arm", "back", "chest", "ear", "face", "foot", "forearm", "hand", "lip",
           "neck", "nose", "scalp", "thigh"]
NOTE_TEXT = {
    "itch": ("It itches.", "It does not itch.", "Itching unknown."),
    "hurt": ("It hurts.", "It does not hurt.", "Pain unknown."),
    "bleed": ("It has bled.", "It has not bled.", "Bleeding unknown."),
    "raised": ("It is raised.", "It is flat.", "Elevation unknown."),
}
BLUE, GREY, INK, INK2 = "#2a78d6", "#a9a8a2", "#0b0b0b", "#52514e"


def load_into(model, state):
    names = {n for n, p in model.named_parameters() if p.requires_grad}
    missing, extra = names - set(state), set(state) - names
    assert not missing and not extra, f"checkpoint does not match (missing {sorted(missing)[:3]})"
    model.load_state_dict(state, strict=False)


def build(run, checkpoint, device, text_folder):
    a = torch.load(mp.path(f"09.2_model_{run}.pt"), map_location="cpu",
                   weights_only=False)["args"]
    ck = torch.load(mp.path(f"09.2_{'last' if checkpoint == 'last' else 'model'}_{run}.pt"),
                    map_location="cpu", weights_only=False)
    model = mm.MedMoLE(mode=a["mode"], n_experts=a["experts"], rank=a["rank"], top_k=a["top_k"],
                       targets=tuple(a["targets"].split(",")), head_init="text",
                       use_text=not a["no_text"], route=a.get("route", "token"),
                       backbone=a.get("backbone", "biomedclip"), text_folder=text_folder,
                       load_notes=False)
    before = dict(heads=[h.detach().clone() for h in model.heads],
                  scale=model.logit_scale.detach().clone())
    load_into(model, ck["state"])
    return model.to(device).eval(), a, int(ck["epoch"]), before


def head_logits(model, f, k, note):
    scale = model.logit_scale.clamp(max=LOG100).exp()
    out = scale * f @ F.normalize(model.heads[k], dim=-1).T
    if note is not None and k == model.pad_id and model.use_text:
        out = out + model.text_head(note)
    return out


def routing_similarity(gates, reference):
    return 1 - 0.5 * np.abs(reference - gates[None]).sum(-1).mean(-1)


def flag_margin(gates, reference, k):
    sims = routing_similarity(gates, reference)
    return float(sims.max() - sims[k])


def task_flag(demo, gates, task):
    k = TASKS.index(task)
    sims = routing_similarity(gates, demo.reference)
    best = int(np.argmax(sims))
    if best == k or flag_margin(gates, demo.reference, k) <= demo.threshold[k]:
        return ""
    an = lambda w: ("an " if w[0] in "AEIOU" else "a ") + f"**{w}**"
    return (f"\n\n**⚠ Check the task.** The router handles this image clearly more like "
            f"{an(SHORT[TASKS[best]])} image than {an(SHORT[task])} image. The answers use the "
            f"{SHORT[task]} task head, so they may mean nothing. (Real {SHORT[task]} images get "
            "this warning only about 5% of the time.)")


def sentence(age, region, itch, hurt, bleed, raised):
    pick = lambda field, value: NOTE_TEXT[field][YNU.index(value)]
    return " ".join([f"Patient aged {int(age)}.", f"Lesion on the {region}.", pick("itch", itch),
                     pick("hurt", hurt), pick("bleed", bleed), pick("raised", raised)])


def parse(text):
    age = int(re.search(r"Patient aged (\d+)\.", text).group(1))
    region = re.search(r"Lesion on the (.+?)\.", text).group(1)
    fields = [next(YNU[i] for i, s in enumerate(NOTE_TEXT[f]) if s in text) for f in NOTE_TEXT]
    return [age, region, *fields]


class Demo:
    def __init__(self, a):
        t0 = time.time()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.a = a
        self.test = ms.open_test(a.sample)
        self.labels, self.numbers = self.test.labels, self.test.numbers
        print("test images: " + (f"the sample of {sum(map(len, self.numbers.values()))} in demo/"
                                 if self.test.packed else "all of data/"))
        if not DOWNLOADED:
            print("first start: downloading BiomedCLIP from Hugging Face (about 800 MB) ...")
        print(f"loading the two models on {self.device} ...")
        self.frozen, _, self.frozen_epoch, before = build(a.frozen, a.checkpoint, self.device,
                                                          self.test.folder)
        self.zs_heads = [h.to(self.device) for h in before["heads"]]
        self.zs_scale = before["scale"].to(self.device)
        self.moe, moe_args, self.moe_epoch, _ = build(a.moe, a.checkpoint, self.device,
                                                      self.test.folder)
        assert moe_args["mode"] == "mole", "--moe must be a MedMoLE run (one with a router)"

        names = torch.load(os.path.join(self.test.folder, ms.CLASSES))["names"]
        self.names = {t: [n[:1].upper() + n[1:] for n in names[t]] for t in TASKS}
        if len(self.names[PAD]) == len(PAD_ABBR):
            self.names[PAD] = [f"{n} ({ab})" for n, ab in zip(self.names[PAD], PAD_ABBR)]

        self.normalize = T.Normalize(md.MEAN, md.STD)
        self.text_model, self.tokenizer, self.note_cache = None, None, {}
        self.kinds = self.find_kinds()
        self.reference, self.threshold = self.router_reference()
        self.rng = np.random.default_rng()
        print(f"ready in {time.time() - t0:.0f} s")

    def find_kinds(self):
        out = {t: {KINDS[0]: np.arange(len(self.labels[t]))} for t in TASKS}
        if not os.path.exists(PREDS):
            print("no 11.3_test_predictions.npz: the picker offers any test image only")
            return out
        p = np.load(PREDS)
        for t in TASKS:
            keys = [f"{self.a.moe}__{self.a.checkpoint}__{t}", f"{self.a.frozen}__{self.a.checkpoint}__{t}"]
            if not all(k in p.files for k in keys):
                continue
            m, f, y = p[keys[0]], p[keys[1]], self.labels[t]
            out[t].update({KINDS[1]: np.flatnonzero((m == y) & (f != y)),
                           KINDS[2]: np.flatnonzero((f == y) & (m != y)),
                           KINDS[3]: np.flatnonzero(m != y)})
        return out

    @torch.no_grad()
    def router_reference(self):
        tag = f"{self.a.moe}|{self.a.checkpoint}|{self.a.ref_images}|v2"
        if os.path.exists(REFERENCE):
            saved = np.load(REFERENCE)
            if str(saved["tag"]) == tag:
                return saved["shares"], saved["threshold"]
        if self.test.packed:
            raise SystemExit("the routing averages of this run need the validation images in data/")
        print(f"measuring each task's average routing on {self.a.ref_images} val images "
              "(first start only) ...")
        per_image = []
        for t in TASKS:
            data = md.TaskData(t, "val")
            n = min(self.a.ref_images, len(data))
            parts = []
            for s in range(0, n, 50):
                x = torch.stack([data[i][0] for i in range(s, min(n, s + 50))]).to(self.device)
                parts.append(self.routing(x).transpose(1, 0, 2))
            per_image.append(np.concatenate(parts))
        shares = np.stack([g.mean(0) for g in per_image])
        threshold = np.array([np.quantile([flag_margin(g, shares, k) for g in imgs], 0.95)
                              for k, imgs in enumerate(per_image)])
        np.savez(REFERENCE, shares=shares, threshold=threshold, tag=tag)
        return shares, threshold

    def routing(self, x):
        self.moe.ctx.update(record=True, per_image=[], usage=[], task=None)
        with torch.autocast(self.device, dtype=torch.float16, enabled=self.device == "cuda"):
            self.moe.visual(x)
        self.moe.ctx["record"] = False
        return torch.stack(self.moe.ctx["per_image"]).float().cpu().numpy()

    @torch.no_grad()
    def encode(self, text):
        if text not in self.note_cache:
            if self.text_model is None:
                from open_clip import create_model_from_pretrained, get_tokenizer
                print("loading BiomedCLIP's text half for the new notes ...")
                clip, _ = create_model_from_pretrained(mm.HUB)
                clip.visual = torch.nn.Identity()
                self.text_model, self.tokenizer = clip.to(self.device).eval(), get_tokenizer(mm.HUB)
            tokens = self.tokenizer([text], context_length=256).to(self.device)
            self.note_cache[text] = F.normalize(self.text_model.encode_text(tokens).float(), dim=-1)
        return self.note_cache[text]

    def note_vector(self, index, text):
        if index is not None and text == self.test.notes[index]:
            return torch.from_numpy(self.test.note_vectors[index]).to(self.device)[None]
        return self.encode(text)

    @torch.no_grad()
    def answer(self, x, task, note):
        k = TASKS.index(task)
        x = x.to(self.device)
        for m in (self.frozen, self.moe):
            m.ctx.update(task=torch.full((len(x),), k, device=self.device), usage=[])
        self.moe.ctx.update(record=True, per_image=[])
        with torch.autocast(self.device, dtype=torch.float16, enabled=self.device == "cuda"):
            f0 = F.normalize(self.frozen.visual(x).float(), dim=-1)
            zero = self.zs_scale.clamp(max=LOG100).exp() * f0 @ F.normalize(self.zs_heads[k], dim=-1).T
            frozen = head_logits(self.frozen, f0, k, note)
            f1 = F.normalize(self.moe.visual(x).float(), dim=-1)
            moe = head_logits(self.moe, f1, k, note)
        self.moe.ctx["record"] = False
        gates = torch.stack(self.moe.ctx["per_image"]).float()[:, 0].cpu().numpy()
        probs = [torch.softmax(l.float()[0], -1).cpu().numpy() for l in (zero, frozen, moe)]
        return probs, gates

    def tensor(self, array):
        x = torch.from_numpy(array)
        x = x.unsqueeze(0) if x.ndim == 2 else x.permute(2, 0, 1)
        if x.shape[0] == 1:
            x = x.expand(3, -1, -1)
        return self.normalize(x.float() / 255).contiguous()[None]


def prepare_upload(img, task):
    pil = Image.fromarray(img).convert("L" if task == "organamnist" else "RGB")
    w, h = pil.size
    s = md.SIZE / min(w, h)
    pil = pil.resize((max(md.SIZE, round(w * s)), max(md.SIZE, round(h * s))),
                     Image.Resampling.BICUBIC)
    w, h = pil.size
    left, top = (w - md.SIZE) // 2, (h - md.SIZE) // 2
    return np.asarray(pil.crop((left, top, left + md.SIZE, top + md.SIZE))).copy()


def router_figure(gates, sims, task):
    n_layers, n_books = gates.shape
    fig = Figure(figsize=(7.6, 2.5), dpi=130, layout="constrained")
    fig.patch.set_facecolor("white")
    ax, bx = fig.subplots(1, 2, gridspec_kw=dict(width_ratios=[2.2, 1]))

    data = gates.T
    vmax = max(0.5, float(data.max()))
    ax.pcolormesh(np.arange(n_layers + 1) + 0.5, np.arange(n_books + 1) + 0.5, data,
                  cmap="Blues", vmin=0, vmax=vmax, edgecolors="white", linewidth=2)
    top = np.unravel_index(np.argmax(data), data.shape)
    for b in range(n_books):
        for l in range(n_layers):
            if data[b, l] >= 0.40 or (b, l) == top:
                ax.text(l + 1, b + 1, f"{data[b, l]:.0%}", ha="center", va="center", fontsize=7.5,
                        color="white" if data[b, l] > 0.6 * vmax else INK)
    ax.set_xticks(range(1, n_layers + 1))
    ax.set_yticks(range(1, n_books + 1), [f"E{b + 1}" for b in range(n_books)])
    ax.invert_yaxis()
    ax.set_xlabel("layer", fontsize=8, color=INK2)
    ax.set_title("Share of each expert E1-E4 in each layer (even split = 25%)", fontsize=8.5,
                 loc="left", color=INK)

    order = np.argsort(sims)
    best = int(np.argmax(sims))
    lo, hi = float(sims.min()), float(sims.max())
    span = max(0.02, hi - lo)
    for row, k in enumerate(order):
        bx.plot([sims[k]], [row], "o", ms=8, color=BLUE if k == best else GREY,
                markeredgecolor="white", markeredgewidth=1.5, zorder=3)
        bx.text(sims[k] + 0.08 * span, row, f"{sims[k]:.3f}", va="center", fontsize=7.5, color=INK2)
    bx.set_yticks(range(len(order)), [SHORT[TASKS[k]] for k in order])
    for lab, k in zip(bx.get_yticklabels(), order):
        lab.set_fontweight("bold" if TASKS[k] == task else "normal")
    bx.set_xlim(lo - 0.15 * span, hi + 0.45 * span)
    bx.set_ylim(-0.6, len(order) - 0.4)
    bx.grid(axis="x", color="#e4e3df", linewidth=0.8)
    bx.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3))
    bx.set_title("Alike to each task's average\nrouting (1 = identical)", fontsize=8.5,
                 loc="left", color=INK)

    for a_ in (ax, bx):
        a_.tick_params(length=0, labelsize=7.5, colors=INK2)
        for s in a_.spines.values():
            s.set_visible(False)
    return fig


def check(demo, n):
    if not os.path.exists(PREDS):
        raise SystemExit("11.3_test_predictions.npz not found: run step 11 first")
    p = np.load(PREDS)
    ck = demo.a.checkpoint
    print(f"\nthe page vs step 11, up to {n} test images per task "
          f"({demo.a.moe} and {demo.a.frozen}, {ck} checkpoint):")
    print(f"  {'task':12s} {'zero-shot':>10s} {'frozen':>10s} {'MedMoLE':>10s}   router finds task"
          "   false 'check the task' warnings")
    total_same, total = 0, 0
    for k, t in enumerate(TASKS):
        numbers = demo.numbers[t]
        idx = numbers[np.linspace(0, len(numbers) - 1, min(n, len(numbers))).astype(int)]
        keys = [f"zeroshot__none__{t}", f"{demo.a.frozen}__{ck}__{t}", f"{demo.a.moe}__{ck}__{t}"]
        same, found, warned = np.zeros(3), 0, 0
        for i in idx:
            note = demo.note_vector(i, demo.test.notes[i]) if t == PAD else None
            probs, gates = demo.answer(demo.tensor(demo.test.image(t, i)), t, note)
            for j, key in enumerate(keys):
                same[j] += key in p.files and int(np.argmax(probs[j])) == int(p[key][i])
            found += int(np.argmax(routing_similarity(gates, demo.reference))) == k
            warned += bool(task_flag(demo, gates, t))
        total_same += same.sum()
        total += 3 * len(idx)
        cells = "".join(f"{v / len(idx):>11.1%}" for v in same)
        print(f"  {t:12s}{cells}   {found / len(idx):15.1%}   {warned / len(idx):20.1%}")
    print(f"\nsame answer as step 11 for {total_same / total:.1%} of the checks "
          "(a few near-ties can flip, because step 11 scored 128 images at a time)")


def build_page(demo):
    import gradio as gr

    def view(state, use_notes, fields):
        task, index = state["task"], state["index"]
        note, note_md = None, ""
        if task == PAD:
            text = sentence(*fields)
            if use_notes:
                note = demo.note_vector(index, text)
                note_md = f"The model reads: *{text}*"
            else:
                note_md = "Notes switched off: the trained models see the photo only."
        probs, gates = demo.answer(demo.tensor(state["array"]), task, note)
        names = demo.names[task]
        labels = [{names[c]: float(pr[c]) for c in range(len(names))} for pr in probs]

        if index is not None:
            y = int(demo.labels[task][index])
            marks = ["right ✓" if int(np.argmax(pr)) == y else "wrong ✗" for pr in probs]
            truth = (f"### True answer: {names[y]}\nBefore training: **{marks[0]}**  ·  "
                     f"Frozen: **{marks[1]}**  ·  MedMoLE: **{marks[2]}**")
        else:
            truth = ("### Uploaded image\nNo true answer is known. The selected task decides "
                     "which task head is used, so it should match the image."
                     + task_flag(demo, gates, task))

        sims = routing_similarity(gates, demo.reference)
        layer, book = np.unravel_index(np.argmax(gates), gates.shape)
        best = TASKS[int(np.argmax(sims))]
        router_md = (f"Strongest choice: in layer {layer + 1}, expert E{book + 1} gets "
                     f"**{gates[layer, book]:.0%}** of the weight (an even split would be 25%). "
                     "Over all layers, this image is routed most "
                     f"like an average **{SHORT[best]}** image"
                     + (" (the selected task)." if best == task else f" (selected task: {SHORT[task]})."))
        return [truth, *labels, router_figure(gates, sims, task), router_md, note_md]

    def load_test(task, index, use_notes, info):
        state = dict(task=task, index=int(index), array=demo.test.image(task, index))
        fields = parse(demo.test.notes[index]) if task == PAD else default_fields()
        return [state["array"], int(index), info, gr.update(visible=task == PAD), *fields,
                *view(state, use_notes, fields), state]

    def default_fields():
        return [50, REGIONS[0], "unknown", "unknown", "unknown", "unknown"]

    def pick(task, kind, use_notes):
        group = demo.kinds[task].get(kind, [])
        pool = np.intersect1d(group, demo.numbers[task])
        note = ""
        if len(pool) == 0:
            note = f" (no test images of the kind \"{kind}\" here, so any image)"
            kind, group, pool = KINDS[0], demo.kinds[task][KINDS[0]], demo.numbers[task]
        index = int(demo.rng.choice(pool))
        info = (f"{SHORT[task]} test image #{index}: one of {len(group)} test images"
                + ("" if kind == KINDS[0] else f" where {KIND_PHRASE[kind]}") + note
                + (f" ({len(pool)} of them are in the sample)" if demo.test.packed else ""))
        return load_test(task, index, use_notes, info)

    def by_number(task, number, use_notes):
        n, numbers = len(demo.labels[task]), demo.numbers[task]
        wanted = int(min(max(0, number or 0), n - 1))
        index = int(numbers[np.abs(numbers - wanted).argmin()])
        return load_test(task, index, use_notes, f"{SHORT[task]} test image #{index} of {n}"
                         + ("" if index == wanted else f" (the closest in the sample to #{wanted})"))

    def upload(img, task, use_notes, *fields):
        if img is None:
            return [gr.update()] * (len(LOAD) - 1) + [None]
        state = dict(task=task, index=None, array=prepare_upload(img, task))
        fields = list(fields)
        return [state["array"], None, "Uploaded image, shown as the model sees it (224 x 224).",
                gr.update(visible=task == PAD), *[gr.update()] * 6, *view(state, use_notes, fields),
                state]

    def renotes(state, use_notes, *fields):
        if not state or state["task"] != PAD:
            return [gr.update()] * len(VIEW)
        return view(state, use_notes, list(fields))

    def results_tab():
        table = mp.path("12.7_results_table.csv")
        if os.path.exists(table):
            gr.Markdown("Test split, macro-F1, mean ± spread over 3 seeds (step 12, table 12.7).")
            cols = {"setup": "Setup", "trainable": "Trained numbers", "seeds": "Seeds",
                    "mean_f1": "Mean (5 tasks)", "medmnist_f1": "MedMNIST (4)", "bloodmnist_f1": "Blood",
                    "dermamnist_f1": "Derma", "organamnist_f1": "Organ", "pathmnist_f1": "Path",
                    "pad_ufes20_f1": "PAD"}
            df = pd.read_csv(table)
            df = df[[c for c in cols if c in df.columns]].rename(columns=cols).replace(" ± ", "±", regex=True)
            widths = ["17%", "9%", "7%", "10%", "10%"] + ["9.4%"] * 5
            gr.Dataframe(df, interactive=False, wrap=True, max_height=800,
                         column_widths=widths[:df.shape[1]])
        for f, cap in [("12.1_boost.png", "What training the LoRA experts adds"),
                       ("12.9_ablation.png", "Which part matters: backbone and task-head initialisation"),
                       ("13.4_gephi_task_network.png", "Which tasks the router treats alike (Gephi)"),
                       ("13.3_task_notebook_peak.png", "Which experts each task relies on")]:
            path = mp.path(f)
            if os.path.exists(path):
                gr.Markdown(f"#### {cap}")
                gr.Image(np.asarray(Image.open(path).convert("RGB")), show_label=False, buttons=[],
                         interactive=False)

    theme = gr.themes.Default(primary_hue="blue", neutral_hue="stone",
                              font=["ui-sans-serif", "system-ui", "sans-serif"],
                              font_mono=["ui-monospace", "monospace"])
    css = (".gradio-container {max-width: 1320px !important} "
           ".output-class {padding-top: 44px !important}")
    style_in_launch = "theme" in inspect.signature(gr.Blocks.launch).parameters
    head = ("<script>(function () {var u = new URL(window.location.href);"
            "if (u.searchParams.get('__theme') !== 'light') {"
            "u.searchParams.set('__theme', 'light'); window.location.replace(u.href);}})();</script>")
    style = dict(theme=theme, css=css, head=head)

    with gr.Blocks(title="MedMoLE demo", **({} if style_in_launch else style)) as page:
        gr.Markdown(
            "# MedMoLE: one model, five medical image tasks\n"
            "A frozen BiomedCLIP image model plus 4 small LoRA *experts* in each of its 12 "
            "layers, mixed by a *router* that looks at each image. Pick a task and an image, "
            "and compare the answers before training, with the frozen model, and with MedMoLE.")
        if demo.test.packed:
            gr.Markdown(
                f"This copy runs on a sample of {sum(map(len, demo.numbers.values()))} test images, "
                "chosen to show every class and every kind of result. It holds more mistakes than "
                "the real test split, so see the *Test results* tab for the scores.")
        with gr.Tab("Try it"):
            with gr.Row():
                with gr.Column(scale=4, min_width=320):
                    task = gr.Radio([(TASK_LABEL[t], t) for t in TASKS], value="dermamnist",
                                    label="Task")
                    image = gr.Image(type="numpy", label="Image (upload one, or pick a test image)",
                                     sources=["upload", "clipboard"], height=300)
                    kind = gr.Dropdown(KINDS, value=KINDS[0], label="Kind of test image")
                    with gr.Row():
                        random_btn = gr.Button("Random test image", variant="primary")
                    with gr.Row():
                        number = gr.Number(label="Test image number", precision=0, minimum=0, scale=2)
                        number_btn = gr.Button("Load this number", scale=1)
                    info = gr.Markdown()
                    with gr.Group(visible=False) as notes_box:
                        gr.Markdown("**Patient notes** (PAD-UFES-20 only)")
                        age = gr.Slider(1, 100, step=1, value=50, label="Age")
                        region = gr.Dropdown(REGIONS, value=REGIONS[0], label="Body region")
                        with gr.Row():
                            itch = gr.Radio(YNU, value="unknown", label="Itches?")
                            hurt = gr.Radio(YNU, value="unknown", label="Hurts?")
                        with gr.Row():
                            bleed = gr.Radio(YNU, value="unknown", label="Has bled?")
                            raised = gr.Radio(YNU, value="unknown", label="Raised?")
                        use_notes = gr.Checkbox(True, label="Let the trained models read the notes")
                        notes_btn = gr.Button("Update the answers with these notes")
                with gr.Column(scale=7):
                    truth = gr.Markdown()
                    with gr.Row():
                        out_zero = gr.Label(num_top_classes=3, label="1 · Before training (BiomedCLIP zero-shot)")
                        out_frozen = gr.Label(num_top_classes=3, label="2 · Frozen BiomedCLIP, trained task heads")
                        out_moe = gr.Label(num_top_classes=3, label="3 · MedMoLE v2b (final model)")
                    note_md = gr.Markdown()
                    gr.Markdown("#### Inside MedMoLE: how the router split this image over its 4 experts")
                    plot = gr.Plot(show_label=False)
                    router_md = gr.Markdown()
        with gr.Tab("Test results"):
            results_tab()
        gr.Markdown(
            f"<small>Models: `{demo.a.moe}` and `{demo.a.frozen}`, {demo.a.checkpoint} checkpoint "
            f"(epochs {demo.moe_epoch} and {demo.frozen_epoch}), running on {demo.device}. "
            "A course project, not a medical tool.</small>")

        state = gr.State(None)
        fields = [age, region, itch, hurt, bleed, raised]
        VIEW = [truth, out_zero, out_frozen, out_moe, plot, router_md, note_md]
        LOAD = [image, number, info, notes_box, *fields, *VIEW, state]

        task.change(pick, [task, kind, use_notes], LOAD)
        random_btn.click(pick, [task, kind, use_notes], LOAD)
        number_btn.click(by_number, [task, number, use_notes], LOAD)
        image.upload(upload, [image, task, use_notes, *fields], LOAD)
        notes_btn.click(renotes, [state, use_notes, *fields], VIEW)
        use_notes.change(renotes, [state, use_notes, *fields], VIEW)
        page.load(pick, [task, kind, use_notes], LOAD)
    return page, (style if style_in_launch else {})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--moe", default="mole_e4_r8_routeimage_b0_s0", help="the MedMoLE run to show")
    p.add_argument("--frozen", default="frozen_s0", help="the frozen run to compare with")
    p.add_argument("--checkpoint", default="last", choices=["last", "best"])
    p.add_argument("--ref_images", type=int, default=200, help="val images per task for the routing averages")
    p.add_argument("--check", type=int, nargs="?", const=100, default=0,
                   help="compare with step 11 on this many test images per task, then stop")
    p.add_argument("--sample", action="store_true", help="use the sample in demo/ even if data/ is there")
    p.add_argument("--cpu", action="store_true", help="run without the GPU")
    p.add_argument("--port", type=int, default=7860)
    a = p.parse_args()

    demo = Demo(a)
    if a.check:
        check(demo, a.check)
        return
    page, style = build_page(demo)
    print(f"\nopen http://localhost:{a.port} in a browser (Ctrl+C here stops the page)")
    page.launch(server_name="127.0.0.1", server_port=a.port, **style)


if __name__ == "__main__":
    main()
