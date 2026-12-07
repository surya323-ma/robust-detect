"""White-box and black-box attacks.

Image : FGSM, PGD (L-inf) in [0,1] pixel space.
Text  : FGSM/PGD in embedding space (per-token L2 ball), plus a discrete typo/homoglyph attack.
"""
import random

import torch
import torch.nn.functional as F


class _Eval:
    """Context manager: put a model in eval mode (stable BN/dropout) while crafting attacks."""

    def __init__(self, model):
        self.model, self.was = model, model.training

    def __enter__(self):
        self.model.eval()

    def __exit__(self, *a):
        self.model.train(self.was)


# ------------------------------------------------------------------ images
def fgsm(model, x, y, eps: float):
    with _Eval(model), torch.enable_grad():
        x_adv = x.clone().detach().requires_grad_(True)
        loss = F.cross_entropy(model(x_adv), y)
        grad = torch.autograd.grad(loss, x_adv)[0]
    return (x + eps * grad.sign()).clamp(0, 1).detach()


def pgd(model, x, y, eps: float, alpha: float = None, steps: int = 10, random_start: bool = True):
    alpha = alpha if alpha is not None else 2.5 * eps / max(steps, 1)
    with _Eval(model), torch.enable_grad():
        x_adv = x.clone().detach()
        if random_start:
            x_adv = (x_adv + torch.empty_like(x).uniform_(-eps, eps)).clamp(0, 1)
        for _ in range(steps):
            x_adv.requires_grad_(True)
            loss = F.cross_entropy(model(x_adv), y)
            grad = torch.autograd.grad(loss, x_adv)[0]
            x_adv = x_adv.detach() + alpha * grad.sign()
            x_adv = torch.min(torch.max(x_adv, x - eps), x + eps).clamp(0, 1)
    return x_adv.detach()


def craft_image(model, x, y, name: str, eps: float, steps: int = 10):
    if name == "fgsm":
        return fgsm(model, x, y, eps)
    if name == "pgd":
        return pgd(model, x, y, eps, steps=steps)
    raise ValueError(f"unknown attack {name}")


# ------------------------------------------------------------------ text (embedding space)
def text_pgd(model, input_ids, attention_mask, y, eps: float = 0.5, alpha: float = None,
             steps: int = 5, random_start: bool = True):
    """Returns perturbed *embeddings* (B, L, D). Each real token may move at most `eps` in L2."""
    alpha = alpha if alpha is not None else 2.5 * eps / max(steps, 1)
    mask = attention_mask.unsqueeze(-1).float()
    with _Eval(model), torch.enable_grad():
        emb = model.embed(input_ids).detach()
        delta = torch.randn_like(emb) * 0.01 * mask if random_start else torch.zeros_like(emb)
        for _ in range(steps):
            delta.requires_grad_(True)
            loss = F.cross_entropy(model.forward_embeds(emb + delta, attention_mask), y)
            g = torch.autograd.grad(loss, delta)[0] * mask
            g = g / g.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            delta = delta.detach() + alpha * g
            norm = delta.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            delta = delta * torch.clamp(eps / norm, max=1.0) * mask
    return (emb + delta).detach()


def text_fgsm(model, input_ids, attention_mask, y, eps: float = 0.5):
    return text_pgd(model, input_ids, attention_mask, y, eps=eps, alpha=eps, steps=1, random_start=False)


_HOMOGLYPHS = {"a": "а", "e": "е", "o": "о", "i": "і", "c": "с", "p": "р"}  # Cyrillic look-alikes


def typo_attack(text: str, rate: float = 0.1, seed: int = None) -> str:
    """Black-box discrete attack: adjacent swaps, deletions and homoglyph substitutions."""
    rng = random.Random(seed)
    out = []
    for w in text.split(" "):
        if len(w) > 3 and rng.random() < rate:
            kind = rng.choice(["swap", "drop", "glyph"])
            i = rng.randrange(1, len(w) - 1)
            if kind == "swap":
                w = w[:i] + w[i + 1] + w[i] + w[i + 2:]
            elif kind == "drop":
                w = w[:i] + w[i + 1:]
            else:
                w = "".join(_HOMOGLYPHS.get(c, c) if rng.random() < 0.5 else c for c in w)
        out.append(w)
    return " ".join(out)
