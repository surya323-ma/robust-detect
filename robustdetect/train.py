"""Standard and adversarial training for both modalities.

adv modes : none | fgsm | pgd         (image)   |  none | fgsm | pgd   (text, embedding space)
Loss      : (1 - w) * CE(clean) + w * CE(adversarial)
Model selection uses the mean of clean and robust validation accuracy when adversarial training is on.
"""
import os

import torch
import torch.nn.functional as F
from tqdm import tqdm

from .attacks import craft_image, text_fgsm, text_pgd
from .data import image_loader, text_loader
from .evaluate import eval_image, eval_text
from .models import TextClassifier, build_image_model, save_image_ckpt
from .utils import AverageMeter, get_device, save_json, seed_everything


def train_image(data_root, out, arch="resnet18", epochs=5, batch=32, lr=1e-4, adv="pgd",
                eps=4 / 255, steps=5, adv_weight=0.5, workers=2, size=224, seed=42, pretrained=True):
    seed_everything(seed)
    device = get_device()
    train_dl = image_loader(data_root, "train", batch, size, workers, train=True)
    val_dl = image_loader(data_root, "val", batch, size, workers)
    model = build_image_model(arch, pretrained).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    best, history = -1.0, []
    for ep in range(1, epochs + 1):
        model.train()
        meter = AverageMeter()
        for x, y in tqdm(train_dl, desc=f"epoch {ep}/{epochs}", leave=False):
            x, y = x.to(device), y.to(device)
            loss = F.cross_entropy(model(x), y)
            if adv != "none":
                x_adv = craft_image(model, x, y, adv, eps, steps)
                loss = (1 - adv_weight) * loss + adv_weight * F.cross_entropy(model(x_adv), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            meter.update(loss.item(), x.size(0))
        sched.step()
        clean = eval_image(model, val_dl, device)["acc"]
        robust = eval_image(model, val_dl, device, attack="pgd", eps=eps, steps=steps)["acc"] if adv != "none" else clean
        score = (clean + robust) / 2 if adv != "none" else clean
        history.append({"epoch": ep, "loss": meter.avg, "val_clean_acc": clean, "val_robust_acc": robust})
        print(f"[image] ep{ep} loss={meter.avg:.4f} clean={clean:.3f} robust@{eps * 255:.0f}/255={robust:.3f}")
        if score > best:
            best = score
            save_image_ckpt(model, out, arch, {"adv": adv, "eps": eps, "epochs": ep, "score": score})
    save_json({"history": history, "best": best, "adv": adv}, os.path.splitext(out)[0] + "_history.json")
    return out


def train_text(train_csv, val_csv, out_dir, name="distilbert-base-uncased", epochs=3, batch=16,
               lr=2e-5, adv="pgd", eps=0.5, steps=3, adv_weight=0.5, max_len=128, seed=42):
    seed_everything(seed)
    device = get_device()
    model = TextClassifier(name).to(device)
    train_dl = text_loader(train_csv, model.tokenizer, batch, max_len, shuffle=True)
    val_dl = text_loader(val_csv, model.tokenizer, batch, max_len)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    best, history = -1.0, []
    for ep in range(1, epochs + 1):
        model.train()
        meter = AverageMeter()
        for b in tqdm(train_dl, desc=f"epoch {ep}/{epochs}", leave=False):
            ids, am, y = b["input_ids"].to(device), b["attention_mask"].to(device), b["labels"].to(device)
            loss = F.cross_entropy(model(ids, am), y)
            if adv != "none":
                if adv == "fgsm":
                    emb_adv = text_fgsm(model, ids, am, y, eps)
                else:
                    emb_adv = text_pgd(model, ids, am, y, eps=eps, steps=steps)
                loss = (1 - adv_weight) * loss + adv_weight * F.cross_entropy(model.forward_embeds(emb_adv, am), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            meter.update(loss.item(), ids.size(0))
        clean = eval_text(model, val_dl, device)["acc"]
        robust = eval_text(model, val_dl, device, attack="pgd", eps=eps, steps=steps)["acc"] if adv != "none" else clean
        score = (clean + robust) / 2 if adv != "none" else clean
        history.append({"epoch": ep, "loss": meter.avg, "val_clean_acc": clean, "val_robust_acc": robust})
        print(f"[text] ep{ep} loss={meter.avg:.4f} clean={clean:.3f} robust(eps={eps})={robust:.3f}")
        if score > best:
            best = score
            model.save(out_dir)
    save_json({"history": history, "best": best, "adv": adv, "eps": eps}, os.path.join(out_dir, "history.json"))
    return out_dir
