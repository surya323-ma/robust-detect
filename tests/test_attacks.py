import torch
import torch.nn as nn
import torch.nn.functional as F

from robustdetect.attacks import fgsm, pgd, typo_attack
from robustdetect.explain import GradCAM, explanation_stability


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 4, 3, padding=1)
        self.fc = nn.Linear(4, 2)

    def forward(self, x):
        h = F.relu(self.conv(x))
        return self.fc(h.mean((2, 3)))


def _batch():
    torch.manual_seed(0)
    return torch.rand(4, 3, 16, 16), torch.tensor([0, 1, 0, 1])


def test_fgsm_budget_and_range():
    m, (x, y) = Tiny(), _batch()
    adv = fgsm(m, x, y, 4 / 255)
    assert (adv - x).abs().max() <= 4 / 255 + 1e-6
    assert adv.min() >= 0 and adv.max() <= 1


def test_pgd_budget_and_loss_increase():
    m, (x, y) = Tiny(), _batch()
    adv = pgd(m, x, y, 8 / 255, steps=10)
    assert (adv - x).abs().max() <= 8 / 255 + 1e-6
    assert F.cross_entropy(m(adv), y) >= F.cross_entropy(m(x), y) - 1e-6


def test_attack_restores_train_mode():
    m, (x, y) = Tiny(), _batch()
    m.train()
    pgd(m, x, y, 2 / 255, steps=2)
    assert m.training


def test_gradcam_shape_and_range():
    m, (x, _) = Tiny(), _batch()
    with GradCAM(m, m.conv) as cam:
        c, logits = cam(x)
    assert c.shape == (4, 16, 16) and logits.shape == (4, 2)
    assert c.min() >= 0 and c.max() <= 1 + 1e-6


def test_stability_identity():
    a = torch.rand(16, 16)
    assert abs(explanation_stability(a, a) - 1.0) < 1e-5


def test_typo_attack_changes_text_but_keeps_length_scale():
    s = "the government released official figures yesterday morning"
    out = typo_attack(s, rate=1.0, seed=1)
    assert out != s and abs(len(out.split()) - len(s.split())) == 0
