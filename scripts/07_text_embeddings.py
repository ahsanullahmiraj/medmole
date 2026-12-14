"""Step 07: Compute the BiomedCLIP text vectors of the class descriptions and patient notes once."""

import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from medmnist import INFO
from open_clip import create_model_from_pretrained, get_tokenizer
from sklearn.metrics import f1_score

import medmole_data as md
import medmole_paths as mp

STEP = "07"
HUB = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"

PAD_NAMES = {"ACK": "actinic keratosis", "BCC": "basal cell carcinoma", "MEL": "melanoma",
             "NEV": "melanocytic nevus", "SCC": "squamous cell carcinoma",
             "SEK": "seborrheic keratosis"}

TEMPLATES = {
    "bloodmnist": ["a microscopy image of a {} blood cell",
                   "a peripheral blood smear showing a {}",
                   "a stained blood cell: {}"],
    "dermamnist": ["a dermatoscopy image of {}",
                   "a dermoscopic image of a skin lesion: {}",
                   "{} seen under a dermatoscope"],
    "organamnist": ["an abdominal CT scan showing the {}",
                    "an axial CT slice of the {}",
                    "a computed tomography image of the {}"],
    "pathmnist": ["a histopathology image of {}",
                  "an H&E stained colorectal tissue patch showing {}",
                  "a microscopy image of colorectal tissue: {}"],
    "pad_ufes20": ["a clinical photo of a skin lesion: {}",
                   "a smartphone photo of {} on the skin",
                   "a close-up photo of {}"],
}


def class_names(task):
    if task == "pad_ufes20":
        return [PAD_NAMES[k] for k in sorted(PAD_NAMES)]
    names = [INFO[task]["label"][str(i)].lower() for i in range(len(INFO[task]["label"]))]
    if task == "organamnist":
        names = [f"{n.split('-')[1]} {n.split('-')[0]}" if "-" in n else n for n in names]
    if task == "bloodmnist":
        names = [n.split("(")[0].strip() for n in names]
    return names


@torch.no_grad()
def embed(model, tokenizer, texts, batch=256):
    out = []
    for s in range(0, len(texts), batch):
        tokens = tokenizer(texts[s:s + batch], context_length=256).to("cuda")
        out.append(F.normalize(model.encode_text(tokens).float(), dim=-1).cpu())
    return torch.cat(out)


@torch.no_grad()
def zero_shot(model, task, class_emb):
    preds, truth = [], []
    w = class_emb.to("cuda")
    for x, y in md.eval_loader(task, "val", batch_size=128, workers=4):
        with torch.autocast("cuda", dtype=torch.float16):
            v = model.encode_image(x.to("cuda", non_blocking=True))
        preds.append((F.normalize(v.float(), dim=-1) @ w.T).argmax(1).cpu())
        truth.append(y)
    preds, truth = torch.cat(preds).numpy(), torch.cat(truth).numpy()
    return (preds == truth).mean(), f1_score(truth, preds, average="macro", zero_division=0)


def main():
    print("loading BiomedCLIP ...")
    model, _ = create_model_from_pretrained(HUB)
    tokenizer = get_tokenizer(HUB)
    model = model.to("cuda").eval()

    saved, prompt_rows = {"tasks": md.TASKS, "names": {}, "prompts": {}, "emb": {}}, []
    for task in md.TASKS:
        names = class_names(task)
        per_template = [embed(model, tokenizer, [t.format(n) for n in names])
                        for t in TEMPLATES[task]]
        saved["emb"][task] = F.normalize(torch.stack(per_template).mean(0), dim=-1)
        saved["names"][task] = names
        saved["prompts"][task] = TEMPLATES[task]
        for i, n in enumerate(names):
            prompt_rows.append(dict(task=task, class_id=i, class_name=n,
                                    descriptions=" | ".join(t.format(n) for t in TEMPLATES[task])))
        print(f"{task:12s} {len(names):2d} classes -> vectors {tuple(saved['emb'][task].shape)}")
    torch.save(saved, os.path.join(md.DATA, "text_class_embeddings.pt"))
    pd.DataFrame(prompt_rows).to_csv(mp.path(f"{STEP}.1_class_prompts.csv"), index=False)

    for split in ("train", "val", "test"):
        notes = pd.read_csv(os.path.join(md.DATA, f"pad_ufes20_{split}.csv"))
        vecs = embed(model, tokenizer, notes["text"].tolist()).numpy().astype(np.float32)
        n_images = len(np.load(os.path.join(md.DATA, f"pad_ufes20_{split}_labels.npy")))
        assert len(vecs) == n_images, "sentence and photo counts differ"
        np.save(os.path.join(md.DATA, f"pad_ufes20_{split}_text.npy"), vecs)
        print(f"pad_ufes20 {split:5s}: {len(vecs)} sentences -> vectors {vecs.shape}")

    before = {}
    old = mp.path("02.1_zeroshot.csv")
    if os.path.exists(old):
        before = pd.read_csv(old).set_index("task")["accuracy"].to_dict()
    rows = []
    print("\nzero-shot on val (no training), new descriptions:")
    for task in md.TASKS:
        acc, f1 = zero_shot(model, task, saved["emb"][task])
        b = before.get(task)
        rows.append(dict(task=task, accuracy=round(acc, 4), macro_f1=round(f1, 4),
                         step02_accuracy=b))
        print(f"  {task:12s} acc {acc:6.1%}  macro-F1 {f1:5.3f}"
              + (f"   (step 02: {b:5.1%})" if b is not None else ""))
    pd.DataFrame(rows).to_csv(mp.path(f"{STEP}.2_zeroshot_val.csv"), index=False)
    print(f"\nsaved {STEP}.1_class_prompts.csv, {STEP}.2_zeroshot_val.csv and the text vectors in data/")


if __name__ == "__main__":
    main()
