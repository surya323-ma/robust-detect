"""Robustness + generalisation evaluation."""
import os

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score, roc_auc_score
from tqdm import tqdm

from .attacks import craft_image, text_fgsm, text_pgd, typo_attack
from .explain import GradCAM, explanation_stability
from .models import image_target_layer
from .utils import save_json


def _metrics(y_true, y_pred, p_fake):
    y_true, y_pred, p_fake = map(np.asarray, (y_true, y_pred, p_fake))
    out = {"acc": float((y_true == y_pred).mean()), "f1": float(f1_score(y_true, y_pred, zero_division=0))}
    out["auc"] = float(roc_auc_score(y_true, p_fake)) if len(set(y_true.tolist())) == 2 else float("nan")
    out["n"] = int(len(y_true))
    return out


# ------------------------------------------------------------------ images
def eval_image(model, loader, device, attack: str = None, eps: float = 0.0, steps: int = 10, max_batches=None):
    model.eval()
    ys, preds, probs = [], [], []
    for i, (x, y) in enumerate(loader):
        if max_batches and i >= max_batches:
            break
        x, y = x.to(device), y.to(device)
        if attack and eps > 0:
            x = craft_image(model, x, y, attack, eps, steps)
        with torch.no_grad():
            p = F.softmax(model(x), -1)
        ys += y.tolist()
        preds += p.argmax(1).tolist()
        probs += p[:, 1].tolist()
    return _metrics(ys, preds, probs)


def image_robustness_curve(model, loader, device, eps_list=(0, 1, 2, 4, 8), attacks=("fgsm", "pgd"),
                           steps=10, max_batches=None):
    """eps_list in units of 1/255."""
    res = {}
    for atk in attacks:
        res[atk] = {str(e): eval_image(model, loader, device, atk, e / 255, steps, max_batches)["acc"] for e in eps_list}
    return res


def image_explanation_stability(model, loader, device, eps=4 / 255, steps=10, max_batches=5):
    """Mean Grad-CAM correlation between clean and PGD-perturbed inputs (higher = more trustworthy evidence)."""
    scores = []
    with GradCAM(model, image_target_layer(model)) as cam:
        for i, (x, y) in enumerate(loader):
            if i >= max_batches:
                break
            x, y = x.to(device), y.to(device)
            x_adv = craft_image(model, x, y, "pgd", eps, steps)
            c0, _ = cam(x)
            c1, _ = cam(x_adv)
            scores += [explanation_stability(a, b) for a, b in zip(c0, c1)]
    return float(np.mean(scores)) if scores else float("nan")


# ------------------------------------------------------------------ text
def eval_text(model, loader, device, attack: str = None, eps: float = 0.0, steps: int = 3,
              typo_rate: float = 0.0, max_batches=None):
    model.eval()
    ys, preds, probs = [], [], []
    for i, b in enumerate(loader):
        if max_batches and i >= max_batches:
            break
        y = b["labels"].to(device)
        if typo_rate > 0:
            texts = [typo_attack(t, typo_rate, seed=j) for j, t in enumerate(b["texts"])]
            enc = model.tokenizer(texts, truncation=True, max_length=b["input_ids"].size(1),
                                  padding=True, return_tensors="pt").to(device)
            ids, am = enc["input_ids"], enc["attention_mask"]
        else:
            ids, am = b["input_ids"].to(device), b["attention_mask"].to(device)
        if attack and eps > 0:
            emb = (text_fgsm(model, ids, am, y, eps) if attack == "fgsm"
                   else text_pgd(model, ids, am, y, eps=eps, steps=steps))
            with torch.no_grad():
                logits = model.forward_embeds(emb, am)
        else:
            with torch.no_grad():
                logits = model(ids, am)
        p = F.softmax(logits, -1)
        ys += y.tolist()
        preds += p.argmax(1).tolist()
        probs += p[:, 1].tolist()
    return _metrics(ys, preds, probs)


def text_robustness_curve(model, loader, device, eps_list=(0, 0.1, 0.25, 0.5, 1.0), typo_rates=(0, 0.05, 0.1, 0.2),
                          steps=3, max_batches=None):
    return {
        "embedding_fgsm": {str(e): eval_text(model, loader, device, "fgsm", e, max_batches=max_batches)["acc"] for e in eps_list},
        "embedding_pgd": {str(e): eval_text(model, loader, device, "pgd", e, steps, max_batches=max_batches)["acc"] for e in eps_list},
        "typo": {str(r): eval_text(model, loader, device, typo_rate=r, max_batches=max_batches)["acc"] for r in typo_rates},
    }


# ------------------------------------------------------------------ cross-dataset
def cross_dataset_matrix(runs: dict, tests: dict, evaluator):
    """runs: {train_name: model}; tests: {test_name: loader}; evaluator(model, loader) -> metrics dict.
    Returns matrix[train][test] = metrics, and the generalisation gap (in-domain minus mean out-of-domain acc)."""
    matrix = {tr: {te: evaluator(m, dl) for te, dl in tests.items()} for tr, m in runs.items()}
    gaps = {}
    for tr in runs:
        in_dom = matrix[tr].get(tr, {}).get("acc")
        others = [v["acc"] for te, v in matrix[tr].items() if te != tr]
        if in_dom is not None and others:
            gaps[tr] = float(in_dom - np.mean(others))
    return {"matrix": matrix, "generalisation_gap": gaps}


def plot_curves(curves: dict, title: str, xlabel: str, path: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 4))
    for name, series in curves.items():
        xs = list(series.keys())
        ax.plot(xs, [series[x] for x in xs], marker="o", label=name)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("accuracy")
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    ax.legend()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path
