"""The MedMoLE model: a frozen ViT-B/16 with LoRA experts, a router and one head per task."""

import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def report_no_gpu_as_none():
    try:
        torch.accelerator.current_accelerator()
    except RuntimeError:
        torch.accelerator.current_accelerator = lambda: None


report_no_gpu_as_none()

from open_clip import create_model_from_pretrained

import medmole_data as md

HUB = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
IMAGENET = "vit_base_patch16_224.augreg2_in21k_ft_in1k"
MODES = ["frozen", "lora", "lora_per_task", "mole_avg", "mole"]
BACKBONES = ["biomedclip", "imagenet"]


class ImageNetViT(nn.Module):
    def __init__(self):
        super().__init__()
        import timm
        self.trunk = timm.create_model(IMAGENET, pretrained=True, num_classes=0)
        cfg = timm.data.resolve_model_data_config(self.trunk)
        self.register_buffer("clip_mean", torch.tensor(md.MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("clip_std", torch.tensor(md.STD).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("own_mean", torch.tensor(cfg["mean"]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("own_std", torch.tensor(cfg["std"]).view(1, 3, 1, 1), persistent=False)
        self.output_dim = self.trunk.num_features

    def forward(self, x):
        pixels = x * self.clip_std + self.clip_mean
        return self.trunk((pixels - self.own_mean) / self.own_std)


class MoLELinear(nn.Module):
    def __init__(self, base, n_experts, rank, gating, ctx, top_k=0, alpha=None, route="token"):
        super().__init__()
        self.base, self.gating, self.ctx, self.top_k = base, gating, ctx, top_k
        self.route = route
        self.n = n_experts
        self.scale = (alpha or 2 * rank) / rank
        bound = 1 / math.sqrt(base.in_features)
        self.A = nn.Parameter(torch.empty(n_experts, base.in_features, rank).uniform_(-bound, bound))
        self.B = nn.Parameter(torch.zeros(n_experts, rank, base.out_features))
        self.router = None
        if gating == "router":
            self.router = nn.Linear(base.in_features, n_experts)
            nn.init.normal_(self.router.weight, std=0.01)
            nn.init.zeros_(self.router.bias)

    def gates(self, x):
        b, t, _ = x.shape
        if self.gating == "uniform":
            return x.new_full((b, t, self.n), 1.0 / self.n)
        if self.gating == "task":
            g = F.one_hot(self.ctx["task"], self.n).to(x.dtype)
            return g[:, None, :].expand(b, t, self.n)
        source = x.mean(dim=1, keepdim=True) if self.route == "image" else x
        g = torch.softmax(self.router(source).float(), dim=-1)
        if self.top_k and self.top_k < self.n:
            keep = g.topk(self.top_k, dim=-1).indices
            g = torch.zeros_like(g).scatter(-1, keep, g.gather(-1, keep))
            g = g / g.sum(-1, keepdim=True)
        self.ctx["usage"].append(g.mean(dim=(0, 1)))
        if self.ctx.get("record"):
            self.ctx["per_image"].append(g.mean(dim=1).detach())
        return g.to(x.dtype).expand(b, t, self.n)

    def forward(self, x):
        h = torch.einsum("bti,nir->btnr", x, self.A)
        h = h * self.gates(x).unsqueeze(-1)
        return self.base(x) + self.scale * torch.einsum("btnr,nro->bto", h, self.B)


class MedMoLE(nn.Module):
    def __init__(self, mode="mole", n_experts=4, rank=8, top_k=0, targets=("qkv",),
                 head_init="text", use_text=True, route="token", backbone="biomedclip",
                 text_folder=None, load_notes=True):
        super().__init__()
        assert mode in MODES, f"mode must be one of {MODES}"
        assert route in ("token", "image"), "route must be 'token' or 'image'"
        assert backbone in BACKBONES, f"backbone must be one of {BACKBONES}"
        self.mode, self.use_text, self.backbone = mode, use_text, backbone
        if backbone == "biomedclip":
            clip, _ = create_model_from_pretrained(HUB)
            self.visual = clip.visual
            start = clip.logit_scale.detach().clone().clamp(max=math.log(100))
            del clip
        else:
            self.visual = ImageNetViT()
            start = torch.tensor(math.log(100))
            head_init = "random"
        for p in self.visual.parameters():
            p.requires_grad_(False)
        self.logit_scale = nn.Parameter(start)

        self.ctx = {"task": None, "usage": [], "record": False, "per_image": []}
        n = {"frozen": 0, "lora": 1, "lora_per_task": len(md.TASKS),
             "mole_avg": n_experts, "mole": n_experts}[mode]
        gating = {"lora": "uniform", "lora_per_task": "task",
                  "mole_avg": "uniform", "mole": "router"}.get(mode)
        self.n_layers = 0
        if n:
            for name, module in list(self.visual.named_modules()):
                parent_name, _, leaf = name.rpartition(".")
                if leaf in targets and isinstance(module, nn.Linear) and ".blocks." in f".{name}.":
                    setattr(self.visual.get_submodule(parent_name), leaf,
                            MoLELinear(module, n, rank, gating, self.ctx, top_k, route=route))
                    self.n_layers += 1
            assert self.n_layers > 0, f"no layers named {targets} found inside the blocks"

        text = torch.load(os.path.join(text_folder or md.DATA, "text_class_embeddings.pt"))
        dim = 512 if backbone == "biomedclip" else self.visual.output_dim
        heads = []
        for task in md.TASKS:
            w = text["emb"][task].clone().float()
            if head_init == "random":
                w = F.normalize(torch.randn(w.shape[0], dim), dim=-1)
            heads.append(nn.Parameter(w))
        self.heads = nn.ParameterList(heads)

        self.pad_id = md.TASKS.index("pad_ufes20")
        self.text_head = nn.Linear(512, len(text["names"]["pad_ufes20"]))
        nn.init.zeros_(self.text_head.weight)
        nn.init.zeros_(self.text_head.bias)
        for split in ("train", "val", "test") if load_notes else ():
            notes = np.load(os.path.join(md.DATA, f"pad_ufes20_{split}_text.npy"))
            self.register_buffer(f"notes_{split}", torch.from_numpy(notes), persistent=False)

    def trainable(self):
        return [p for p in self.parameters() if p.requires_grad]

    def forward(self, x, task, index=None, split="train"):
        self.ctx["task"], self.ctx["usage"] = task, []
        f = F.normalize(self.visual(x).float(), dim=-1)
        scale = self.logit_scale.clamp(max=math.log(100)).exp()
        out = {}
        for k in task.unique().tolist():
            rows = (task == k).nonzero(as_tuple=True)[0]
            logits = scale * f[rows] @ F.normalize(self.heads[k], dim=-1).T
            if k == self.pad_id and self.use_text and index is not None:
                notes = getattr(self, f"notes_{split}")[index[rows]]
                logits = logits + self.text_head(notes)
            out[k] = (rows, logits)
        return out

    def balance_loss(self):
        if not self.ctx["usage"]:
            return torch.zeros((), device=self.logit_scale.device)
        p = torch.stack(self.ctx["usage"])
        return (p.shape[1] * (p ** 2).sum(1) - 1).mean()
