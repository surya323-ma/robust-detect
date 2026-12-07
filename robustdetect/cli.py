"""python -m robustdetect.cli <command> ..."""
import argparse
import os

from .utils import get_device, save_json


def _kv(items):
    out = {}
    for it in items:
        k, v = it.split("=", 1)
        out[k] = v
    return out


def main():
    ap = argparse.ArgumentParser(prog="robustdetect")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("train-image")
    p.add_argument("--data", required=True)
    p.add_argument("--out", default="checkpoints/image.pt")
    p.add_argument("--arch", default="resnet18")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--adv", choices=["none", "fgsm", "pgd"], default="pgd")
    p.add_argument("--eps", type=float, default=4.0, help="in 1/255 units")
    p.add_argument("--no-pretrained", action="store_true")

    p = sub.add_parser("train-text")
    p.add_argument("--data", required=True, help="dir with train.csv and val.csv")
    p.add_argument("--out", default="checkpoints/text")
    p.add_argument("--model", default="distilbert-base-uncased")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--adv", choices=["none", "fgsm", "pgd"], default="pgd")
    p.add_argument("--eps", type=float, default=0.5)

    p = sub.add_parser("eval-image")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--split", default="test")
    p.add_argument("--name", default="image")
    p.add_argument("--max-batches", type=int, default=None)

    p = sub.add_parser("eval-text")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--csv", required=True)
    p.add_argument("--name", default="text")
    p.add_argument("--max-batches", type=int, default=None)

    p = sub.add_parser("cross-eval", help="train-on-A / test-on-B generalisation matrix")
    p.add_argument("--modality", choices=["image", "text"], required=True)
    p.add_argument("--runs", nargs="+", required=True, help="name=checkpoint ...")
    p.add_argument("--tests", nargs="+", required=True, help="name=path ... (image root or text csv)")
    p.add_argument("--out", default="results/cross_dataset.json")

    a = ap.parse_args()
    device = get_device()

    if a.cmd == "train-image":
        from .train import train_image
        train_image(a.data, a.out, a.arch, a.epochs, a.batch, adv=a.adv, eps=a.eps / 255,
                    pretrained=not a.no_pretrained)

    elif a.cmd == "train-text":
        from .train import train_text
        train_text(os.path.join(a.data, "train.csv"), os.path.join(a.data, "val.csv"), a.out, a.model,
                   a.epochs, a.batch, adv=a.adv, eps=a.eps)

    elif a.cmd == "eval-image":
        from .data import image_loader
        from .evaluate import (eval_image, image_explanation_stability, image_robustness_curve, plot_curves)
        from .models import load_image_ckpt
        model = load_image_ckpt(a.ckpt, device)
        dl = image_loader(a.data, a.split, batch=32, workers=2)
        report = {"clean": eval_image(model, dl, device, max_batches=a.max_batches),
                  "robustness": image_robustness_curve(model, dl, device, max_batches=a.max_batches),
                  "explanation_stability_pgd4": image_explanation_stability(model, dl, device)}
        save_json(report, f"results/{a.name}_robustness.json")
        plot_curves(report["robustness"], f"{a.name}: accuracy vs L-inf budget", "eps (x/255)", f"results/{a.name}_robustness.png")
        print(report)

    elif a.cmd == "eval-text":
        from .data import text_loader
        from .evaluate import eval_text, text_robustness_curve
        from .models import TextClassifier
        model = TextClassifier.load(a.ckpt, device)
        dl = text_loader(a.csv, model.tokenizer, batch=16)
        report = {"clean": eval_text(model, dl, device, max_batches=a.max_batches),
                  "robustness": text_robustness_curve(model, dl, device, max_batches=a.max_batches)}
        save_json(report, f"results/{a.name}_robustness.json")
        print(report)

    elif a.cmd == "cross-eval":
        from .evaluate import cross_dataset_matrix, eval_image, eval_text
        runs, tests = _kv(a.runs), _kv(a.tests)
        if a.modality == "image":
            from .data import image_loader
            from .models import load_image_ckpt
            models = {k: load_image_ckpt(v, device) for k, v in runs.items()}
            loaders = {k: image_loader(v, "test", batch=32, workers=2) for k, v in tests.items()}
            res = cross_dataset_matrix(models, loaders, lambda m, dl: eval_image(m, dl, device))
        else:
            from .data import text_loader
            from .models import TextClassifier
            models = {k: TextClassifier.load(v, device) for k, v in runs.items()}
            res = {}
            res = cross_dataset_matrix(
                models, {k: v for k, v in tests.items()},
                lambda m, path: eval_text(m, text_loader(path, m.tokenizer, batch=16), device))
        save_json(res, a.out)
        print(res)


if __name__ == "__main__":
    main()
