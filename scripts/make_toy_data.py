"""Generate two small synthetic datasets (A and B) so the whole pipeline runs end to end.

These are NOT real deepfakes. They exist to smoke-test training, attacks, explanations and the
cross-dataset protocol. Swap in FaceForensics++ / Celeb-DF / DFDC (images) and LIAR / FakeNewsNet /
ISOT (text) for real experiments - see README.
"""
import argparse
import io
import os
import random

import numpy as np
import pandas as pd
from PIL import Image


def base_image(style: str, rng, n=64):
    yy, xx = np.mgrid[0:n, 0:n] / n
    if style == "A":  # smooth colour gradients
        img = np.stack([xx * rng.uniform(.3, 1), yy * rng.uniform(.3, 1), (xx + yy) / 2 * rng.uniform(.3, 1)], -1)
    else:  # soft blobs
        img = np.zeros((n, n, 3))
        for _ in range(4):
            cx, cy, r = rng.uniform(0, 1, 3) * [1, 1, .4] + [0, 0, .1]
            blob = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * r ** 2)))
            img += blob[..., None] * rng.uniform(0, 1, 3)
        img /= max(img.max(), 1e-6)
    return img + rng.normal(0, 0.02, img.shape)


def add_artifact(img, style: str, rng):
    n = img.shape[0]
    period = 4 if style == "A" else 6
    grid = (np.indices((n, n)).sum(0) // (period // 2) % 2).astype(float)[..., None]
    return img + grid * rng.uniform(0.04, 0.08) * rng.choice([-1, 1])


def write_images(root, style, counts, seed):
    rng = np.random.default_rng(seed)
    for split, n in counts.items():
        for cls in ("real", "fake"):
            d = os.path.join(root, split, cls)
            os.makedirs(d, exist_ok=True)
            for i in range(n):
                img = base_image(style, rng)
                if cls == "fake":
                    img = add_artifact(img, style, rng)
                im = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
                if style == "B":  # dataset shift: JPEG re-compression
                    buf = io.BytesIO()
                    im.save(buf, "JPEG", quality=75)
                    im = Image.open(buf)
                im.save(os.path.join(d, f"{i:04d}.png"))


REAL_A = ["The city council approved the new transit budget on Tuesday after a public hearing.",
          "Researchers at the university published results of a peer reviewed clinical study.",
          "The ministry released official unemployment figures for the last quarter.",
          "Local officials confirmed the bridge will reopen next month following inspection."]
FAKE_A = ["SHOCKING secret the government does not want you to know about this miracle cure!",
          "Leaked memo PROVES elites are hiding the truth, share before it gets deleted!",
          "Doctors HATE this one trick, mainstream media is silent about the cover up!",
          "You will not believe what they are putting in your water, wake up people!"]
REAL_B = ["According to the agency report, exports grew by two percent compared with last year.",
          "The committee said in a statement that the hearing has been postponed to March.",
          "Engineers completed the scheduled maintenance and service resumed this morning.",
          "The study, funded by a public grant, examined data from twelve hospitals."]
FAKE_B = ["BREAKING: insiders reveal the real reason behind the crisis, nobody is talking about it!!!",
          "Anonymous source claims everything you were told is a lie, spread the word now.",
          "Unbelievable! Celebrity exposes hidden plot, the media refuses to cover it.",
          "They lied to you again, this explosive video changes everything, must watch."]


def write_text(directory, style, counts, seed):
    rng = random.Random(seed)
    real, fake = (REAL_A, FAKE_A) if style == "A" else (REAL_B, FAKE_B)
    os.makedirs(directory, exist_ok=True)
    for split, n in counts.items():
        rows = []
        for _ in range(n):
            rows.append((rng.choice(real) + " " + rng.choice(real), 0))
            rows.append((rng.choice(fake) + " " + rng.choice(real if rng.random() < .5 else fake), 1))
        pd.DataFrame(rows, columns=["text", "label"]).sample(frac=1, random_state=seed).to_csv(
            os.path.join(directory, f"{split}.csv"), index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--n", type=int, default=120, help="train images per class")
    a = ap.parse_args()
    counts = {"train": a.n, "val": max(a.n // 4, 8), "test": max(a.n // 3, 12)}
    for i, s in enumerate("AB"):
        write_images(os.path.join(a.out, "image", f"toy{s}"), s, counts, seed=i)
        write_text(os.path.join(a.out, "text", f"toy{s}"), s, {k: v for k, v in counts.items()}, seed=i)
    print("toy data written to", a.out)
