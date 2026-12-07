"""Inference service: prediction + explanation + live robustness probe."""
import io
import os
import threading

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms.functional import to_tensor

from .attacks import pgd, text_pgd, typo_attack
from .explain import (GradCAM, deletion_fidelity, explanation_stability, integrated_gradients,
                      overlay, pil_to_b64, tensor_to_pil)
from .models import TextClassifier, image_target_layer, load_image_ckpt
from .utils import get_device

IMAGE_CKPT = os.getenv("IMAGE_CKPT", "checkpoints/image.pt")
TEXT_CKPT = os.getenv("TEXT_CKPT", "checkpoints/text")
SPECIAL = {"[CLS]", "[SEP]", "[PAD]", "<s>", "</s>"}


class ModelNotReady(RuntimeError):
    pass


class Predictor:
    def __init__(self):
        self.device = get_device()
        self._image, self._text = None, None
        self._lock = threading.Lock()  # Grad-CAM hooks / attacks are not thread-safe

    # -------------------------------------------------- loading
    def status(self):
        return {"device": str(self.device),
                "image_model": os.path.exists(IMAGE_CKPT),
                "text_model": os.path.isdir(TEXT_CKPT)}

    @property
    def image_model(self):
        if self._image is None:
            if not os.path.exists(IMAGE_CKPT):
                raise ModelNotReady(f"No image checkpoint at {IMAGE_CKPT}. Train one (see README) or set IMAGE_CKPT.")
            self._image = load_image_ckpt(IMAGE_CKPT, self.device)
        return self._image

    @property
    def text_model(self):
        if self._text is None:
            if not os.path.isdir(TEXT_CKPT):
                raise ModelNotReady(f"No text checkpoint at {TEXT_CKPT}. Train one (see README) or set TEXT_CKPT.")
            self._text = TextClassifier.load(TEXT_CKPT, self.device)
        return self._text

    # -------------------------------------------------- image
    def analyze_image(self, data: bytes, eps_255: float = 4.0, steps: int = 10, size: int = 224):
        model = self.image_model
        eps = eps_255 / 255.0
        img = Image.open(io.BytesIO(data)).convert("RGB").resize((size, size))
        x = to_tensor(img).unsqueeze(0).to(self.device)
        with self._lock:
            with GradCAM(model, image_target_layer(model)) as cam:
                c0, logits = cam(x)
                p0 = F.softmax(logits, -1)[0]
                pred = int(p0.argmax())
                x_adv = pgd(model, x, torch.tensor([pred], device=self.device), eps, steps=steps)
                c1, logits_adv = cam(x_adv)
            p1 = F.softmax(logits_adv, -1)[0]
        return {
            "modality": "image",
            "label": "fake" if pred == 1 else "authentic",
            "prob_fake": float(p0[1]),
            "attack": {"name": "PGD", "eps": f"{eps_255:g}/255", "steps": steps,
                       "prob_fake_after": float(p1[1]),
                       "label_after": "fake" if int(p1.argmax()) == 1 else "authentic",
                       "survived": int(p1.argmax()) == pred},
            "explanation_stability": explanation_stability(c0[0], c1[0]),
            "images": {"original": pil_to_b64(tensor_to_pil(x[0])),
                       "evidence": pil_to_b64(overlay(x[0], c0[0])),
                       "attacked": pil_to_b64(tensor_to_pil(x_adv[0])),
                       "attacked_evidence": pil_to_b64(overlay(x_adv[0], c1[0]))},
        }

    # -------------------------------------------------- text
    def analyze_text(self, text: str, eps: float = 0.5, typo_rate: float = 0.1, max_len: int = 128):
        model = self.text_model
        tok = model.tokenizer
        with self._lock:
            enc = tok(text, truncation=True, max_length=max_len, return_tensors="pt").to(self.device)
            ids, am = enc["input_ids"], enc["attention_mask"]
            with torch.no_grad():
                p0 = F.softmax(model(ids, am), -1)[0]
            pred = int(p0.argmax())
            y = torch.tensor([pred], device=self.device)

            attr = integrated_gradients(model, ids, am, target=pred)
            tokens = tok.convert_ids_to_tokens(ids[0])
            scale = attr.abs().max().clamp_min(1e-8)
            scored = [{"token": t, "score": float(s / scale)} for t, s in zip(tokens, attr[0]) if t not in SPECIAL]

            emb_adv = text_pgd(model, ids, am, y, eps=eps, steps=5)
            with torch.no_grad():
                p_emb = F.softmax(model.forward_embeds(emb_adv, am), -1)[0]

            noisy = typo_attack(text, typo_rate, seed=7)
            enc2 = tok(noisy, truncation=True, max_length=max_len, return_tensors="pt").to(self.device)
            with torch.no_grad():
                p_typo = F.softmax(model(enc2["input_ids"], enc2["attention_mask"]), -1)[0]
            attr_typo = integrated_gradients(model, enc2["input_ids"], enc2["attention_mask"], target=pred)
            n = min(attr.size(1), attr_typo.size(1))
            stability = explanation_stability(attr[0, :n], attr_typo[0, :n])

            fid = deletion_fidelity(model, ids, am, attr, k=3)
            rand = torch.rand_like(attr)
            rand_fid = deletion_fidelity(model, ids, am, rand, k=3)

        return {
            "modality": "text",
            "label": "misinformation" if pred == 1 else "reliable",
            "prob_fake": float(p0[1]),
            "tokens": scored,
            "attack": {"embedding_pgd": {"eps": eps, "prob_fake_after": float(p_emb[1]),
                                         "survived": int(p_emb.argmax()) == pred},
                       "typo": {"rate": typo_rate, "text": noisy, "prob_fake_after": float(p_typo[1]),
                                "survived": int(p_typo.argmax()) == pred}},
            "explanation_stability": stability,
            "deletion_fidelity": {"top_tokens": fid, "random_tokens": rand_fid},
        }


predictor = Predictor()
