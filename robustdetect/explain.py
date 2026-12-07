"""Explanation module.

Image : Grad-CAM heatmaps.
Text  : Integrated Gradients over input embeddings -> per-token attributions.
Plus two *trust* metrics that tie explanations to robustness (the project's novelty hook):
  * explanation stability  - does the explanation survive an adversarial perturbation?
  * deletion fidelity      - does removing the highlighted evidence actually change the output?
"""
import base64
import io

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


class GradCAM:
    def __init__(self, model, target_layer):
        self.model, self.acts, self.grads = model, None, None
        self._h = target_layer.register_forward_hook(self._fwd)

    def _fwd(self, module, inp, out):
        self.acts = out
        if out.requires_grad:
            out.register_hook(lambda g: setattr(self, "grads", g))

    def close(self):
        self._h.remove()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

    def __call__(self, x, class_idx=None):
        """x: (B,3,H,W) in [0,1]. Returns cams (B,H,W) in [0,1] and logits."""
        self.model.eval()
        with torch.enable_grad():
            logits = self.model(x)
            idx = logits.argmax(1) if class_idx is None else torch.as_tensor(class_idx, device=x.device).expand(x.size(0))
            self.model.zero_grad(set_to_none=True)
            logits.gather(1, idx[:, None]).sum().backward()
        w = self.grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * self.acts).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
        flat = cam.flatten(1)
        mn, mx = flat.min(1)[0][:, None, None], flat.max(1)[0][:, None, None]
        cam = (cam - mn) / (mx - mn + 1e-8)
        return cam.detach(), logits.detach()


def _colormap(c: np.ndarray) -> np.ndarray:
    r = np.clip(1.5 - np.abs(4 * c - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * c - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * c - 1), 0, 1)
    return np.stack([r, g, b], -1)


def overlay(img: torch.Tensor, cam: torch.Tensor, alpha: float = 0.5) -> Image.Image:
    base = img.detach().cpu().permute(1, 2, 0).numpy()
    heat = _colormap(cam.detach().cpu().numpy())
    out = (1 - alpha) * base + alpha * heat
    return Image.fromarray((np.clip(out, 0, 1) * 255).astype(np.uint8))


def tensor_to_pil(img: torch.Tensor) -> Image.Image:
    return Image.fromarray((img.detach().cpu().permute(1, 2, 0).clamp(0, 1).numpy() * 255).astype(np.uint8))


def pil_to_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def explanation_stability(a: torch.Tensor, b: torch.Tensor) -> float:
    """Pearson correlation between two heatmaps / attribution vectors (1 = identical evidence)."""
    a, b = a.flatten().float(), b.flatten().float()
    a, b = a - a.mean(), b - b.mean()
    denom = a.norm() * b.norm()
    return float((a @ b) / denom) if denom > 0 else 0.0


# ------------------------------------------------------------------ text
def integrated_gradients(model, input_ids, attention_mask, target=None, steps: int = 16):
    """Returns signed per-token attributions (B, L) towards `target` (default: predicted class)."""
    model.eval()
    with torch.enable_grad():
        emb = model.embed(input_ids).detach()
        if target is None:
            target = model.forward_embeds(emb, attention_mask).argmax(1)
        target = torch.as_tensor(target, device=emb.device).expand(emb.size(0))
        total = torch.zeros_like(emb)
        for k in range(1, steps + 1):
            e = (emb * (k / steps)).requires_grad_(True)
            out = model.forward_embeds(e, attention_mask).gather(1, target[:, None]).sum()
            total += torch.autograd.grad(out, e)[0]
    attr = (emb * total / steps).sum(-1) * attention_mask
    return attr.detach()


def token_scores(model, text: str, device, max_len: int = 128, steps: int = 16):
    enc = model.tokenizer(text, truncation=True, max_length=max_len, return_tensors="pt").to(device)
    attr = integrated_gradients(model, enc["input_ids"], enc["attention_mask"], steps=steps)[0]
    tokens = model.tokenizer.convert_ids_to_tokens(enc["input_ids"][0])
    scale = attr.abs().max().clamp_min(1e-8)
    return [{"token": t, "score": float(s / scale)} for t, s in zip(tokens, attr)
            if t not in ("[CLS]", "[SEP]", "[PAD]", "<s>", "</s>")], attr


@torch.no_grad()
def deletion_fidelity(model, input_ids, attention_mask, attr, k: int = 3):
    """Drop the k most-supportive tokens; return mean drop in predicted-class probability.
    Compared against dropping k random tokens by the caller (should be larger for good explanations)."""
    model.eval()
    probs = F.softmax(model(input_ids, attention_mask), -1)
    cls = probs.argmax(1)
    p0 = probs.gather(1, cls[:, None])[:, 0]
    am = attention_mask.clone()
    # never drop special first/last token positions
    scores = attr.clone()
    scores[:, 0] = -1e9
    lens = attention_mask.sum(1)
    for i, L in enumerate(lens):
        scores[i, L - 1] = -1e9
    top = scores.topk(min(k, scores.size(1) - 2), dim=1).indices
    am.scatter_(1, top, 0)
    p1 = F.softmax(model(input_ids, am), -1).gather(1, cls[:, None])[:, 0]
    return (p0 - p1).mean().item()
