import os

import torch
import torch.nn as nn
import torchvision

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class NormalizedModel(nn.Module):
    """Wraps a backbone so inputs live in [0,1] pixel space.

    Attacks and epsilon budgets (e.g. 4/255) are then meaningful in pixel units.
    """

    def __init__(self, backbone: nn.Module, mean=IMAGENET_MEAN, std=IMAGENET_STD):
        super().__init__()
        self.backbone = backbone
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))

    def forward(self, x):
        return self.backbone((x - self.mean) / self.std)


def build_image_model(arch: str = "resnet18", pretrained: bool = True) -> NormalizedModel:
    ctor = getattr(torchvision.models, arch)
    try:
        net = ctor(weights="DEFAULT" if pretrained else None)
    except Exception:  # offline / no cache
        net = ctor(weights=None)
    if not hasattr(net, "fc"):
        raise ValueError("Only ResNet-style backbones (with .fc) are supported here.")
    net.fc = nn.Linear(net.fc.in_features, 2)
    return NormalizedModel(net)


def image_target_layer(model: NormalizedModel) -> nn.Module:
    """Last conv block, used by Grad-CAM."""
    return model.backbone.layer4[-1]


def save_image_ckpt(model, path, arch, meta=None):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save({"arch": arch, "state": model.state_dict(), "meta": meta or {}}, path)


def load_image_ckpt(path, device):
    ck = torch.load(path, map_location=device)
    model = build_image_model(ck["arch"], pretrained=False)
    model.load_state_dict(ck["state"])
    return model.to(device).eval()


class TextClassifier(nn.Module):
    """Transformer classifier exposing an embedding-level interface for attacks / attributions."""

    def __init__(self, name: str = "distilbert-base-uncased"):
        super().__init__()
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.name = name
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=2)

    def embed(self, input_ids):
        return self.model.get_input_embeddings()(input_ids)

    def forward_embeds(self, embeds, attention_mask):
        return self.model(inputs_embeds=embeds, attention_mask=attention_mask).logits

    def forward(self, input_ids, attention_mask):
        return self.model(input_ids=input_ids, attention_mask=attention_mask).logits

    def save(self, directory):
        os.makedirs(directory, exist_ok=True)
        self.model.save_pretrained(directory)
        self.tokenizer.save_pretrained(directory)

    @classmethod
    def load(cls, directory, device):
        return cls(directory).to(device).eval()
