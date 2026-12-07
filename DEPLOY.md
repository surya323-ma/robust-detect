# GitHub and deployment

## 1. Push to GitHub
```bash
cd robust-detect
git init -b main
git add . && git commit -m "RobustDetect: adversarially robust deepfake and misinformation detection"
# create an empty repo on github.com (no README), then:
git remote add origin https://github.com/<you>/robust-detect.git
git push -u origin main
```
CI (`.github/workflows/ci.yml`) runs tests on every push. `docker.yml` publishes an image to `ghcr.io/<you>/robust-detect`.
Data, checkpoints and results are git-ignored on purpose.

## 2. Ship your trained models
Train locally or on Colab, then:
```bash
zip -r text.zip checkpoints/text      # run from inside checkpoints/ so the zip holds the model files at its top level
```
Create a GitHub Release (for example `v1.0`) and upload `image.pt` and `text.zip`.
Copy each asset's download URL; the container fetches them on start.

For the text zip, make sure the files (`config.json`, `model.safetensors`, tokenizer files) sit at the top level of the archive:
```bash
cd checkpoints/text && zip -r ../../text.zip . && cd ../..
```

## 3. Deploy on Render (Docker)
1. Render dashboard -> New -> Blueprint -> pick the repo. It reads `render.yaml`.
2. Set `IMAGE_CKPT_URL` and `TEXT_CKPT_URL` to the release asset URLs.
3. Deploy. The first start downloads models to the persistent disk (`/var/data`) and later starts reuse them.
4. Open the service URL; the chips at the top show which models loaded. `/api/health` is the health check.

Memory: torch plus DistilBERT plus ResNet needs roughly 1-2 GB RAM. A 512 MB plan will be killed. If you only need one modality, leave the other URL unset.
Persistent disks need a paid plan; without a disk, change the three paths in `render.yaml` to `checkpoints/...` and models re-download on each deploy.

## 4. Other targets
* **Any Docker host** (Railway, Fly.io, a VPS): `docker run -p 8000:8000 -e IMAGE_CKPT_URL=... -e TEXT_CKPT_URL=... ghcr.io/<you>/robust-detect:main`
* **Hugging Face Spaces (Docker SDK)**: push the repo, set the port to 8000, add the two URLs as secrets.
* **Local**: `cp .env.example .env`, `make serve`.

## 5. Environment variables
| Name | Default | Meaning |
|---|---|---|
| `IMAGE_CKPT` | `checkpoints/image.pt` | image model file |
| `TEXT_CKPT` | `checkpoints/text` | text model folder |
| `RESULTS_DIR` | `results` | evaluation JSON shown in the Evaluation tab |
| `IMAGE_CKPT_URL` / `TEXT_CKPT_URL` | unset | downloaded on start if the files are missing |
| `PORT` | `8000` | set by most hosts |
