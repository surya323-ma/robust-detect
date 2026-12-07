# RobustDetect

Deepfake and misinformation detection that is tested against adversarial attacks, trained to resist them, and explains itself.

**Deep learning.** A ResNet vision model for images and a DistilBERT transformer for text, both attacked with FGSM and PGD.
**Novelty.**
1. Adversarial training for both modalities (pixel-space PGD for images, embedding-space PGD for text).
2. An explanation module (Grad-CAM for images, Integrated Gradients for text) whose output is itself tested: *does the evidence still point to the same place after an attack?*
3. A cross-dataset protocol (train on A, test on B) that reports a generalisation gap next to robustness.

Stack: PyTorch, Hugging Face Transformers, FastAPI, plain HTML/JS front end, Docker.

## Layout

```
robustdetect/   data.py models.py attacks.py explain.py train.py evaluate.py inference.py cli.py
app/            FastAPI backend (main.py) + web UI (static/index.html)
scripts/        make_toy_data.py   (synthetic data so everything runs end to end)
tests/          attack budget, Grad-CAM, stability and typo-attack tests
results/        JSON + PNG written by the evaluation commands
```

## Quick start (about 10 minutes on CPU with the toy data)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
make train-toy      # generates toy data, trains adversarial + standard models
make eval-toy       # robustness curves + cross-dataset matrices into results/
make serve          # http://localhost:8000
```

The toy data is synthetic (grid artefacts for "fake" images, sensational templates for "fake" text). It proves the pipeline works; it says nothing about real deepfakes. Use real data for any claim you publish.

## Real datasets

| Modality | Suggested sets | Layout |
|---|---|---|
| Image | FaceForensics++ frames, Celeb-DF, DFDC, DFFD | `root/{train,val,test}/{real,fake}/*.jpg` |
| Text | LIAR, FakeNewsNet, ISOT, FEVER claims | `dir/{train,val,test}.csv` with `text,label` (1 = misinformation) |

Split by video / source, never by frame or article, otherwise train and test leak.

```bash
python -m robustdetect.cli train-image --data data/image/ffpp --out checkpoints/ffpp_adv.pt --adv pgd --eps 4 --epochs 8
python -m robustdetect.cli train-text  --data data/text/liar  --out checkpoints/liar_adv   --adv pgd --eps 0.5 --epochs 3
```

## Experiments to run (the report writes itself from these)

1. **Baseline vs adversarial training.** Train with `--adv none` and `--adv pgd`; compare `eval-image` / `eval-text` curves. Expect clean accuracy to drop slightly and robust accuracy to rise sharply.
2. **Attack strength sweep.** Image eps in {1,2,4,8}/255 (FGSM and PGD-10); text embedding eps in {0.1,0.25,0.5,1.0} and typo rates in {0.05,0.1,0.2}.
3. **Cross-dataset generalisation.** `cross-eval` with at least two datasets per modality. Report the matrix and the gap.
4. **Explanation trust.** `explanation_stability_pgd4` (image) and the text stability / deletion-fidelity numbers in the UI. Compare standard and adversarially trained models: robust models usually have steadier heatmaps.
5. **Ablations.** `--adv fgsm` vs `pgd`, adversarial weight, JPEG augmentation on/off (`RandomJPEG` in `data.py`).

## What the metrics mean

* **Robust accuracy**: accuracy on attacked inputs, for a white-box attacker who knows the model.
* **Explanation stability**: Pearson correlation between the explanation on the clean input and on the attacked input. Near 1 means the evidence did not move.
* **Deletion fidelity**: confidence drop after deleting the 3 most-attributed tokens, compared with deleting 3 random tokens. A faithful explanation drops more.
* **Generalisation gap**: in-domain accuracy minus mean accuracy on the other datasets.

## API

| Route | Purpose |
|---|---|
| `GET /api/health` | device and which checkpoints exist |
| `POST /api/analyze/image` | multipart `file`, `eps` (0-16, /255), `steps` |
| `POST /api/analyze/text` | JSON `{text, eps, typo_rate}` |
| `GET /api/report` | everything in `results/*.json` |

Checkpoints are read from `IMAGE_CKPT` (default `checkpoints/image.pt`) and `TEXT_CKPT` (default `checkpoints/text`). If they are missing the API answers 503 with a message saying so.

## Docker / deploy

```bash
docker build -t robustdetect .
docker run -p 8000:8000 -v $PWD/checkpoints:/srv/checkpoints -v $PWD/results:/srv/results robustdetect
```

On Render or similar, use the Dockerfile and mount or bake in your checkpoints.

## GitHub and deployment

See [DEPLOY.md](DEPLOY.md) for pushing to GitHub, CI, the Docker image and Render.

## Tests

```bash
pytest -q
```

## Honest limitations

* Embedding-space text attacks are a strong *training signal* and a fair robustness probe, but they are not valid sentences. The typo/look-alike attack is the discrete counterpart; add TextFooler or BERT-Attack for a stricter text benchmark.
* PGD robustness does not prove robustness. Add AutoAttack (`torchattacks`) before making strong claims.
* Detectors that look good on one deepfake generator often fail on the next. The cross-dataset numbers are the ones to trust.
* Misinformation detection from text alone finds style, not truth. Treat outputs as a triage signal and keep a human in the loop.
