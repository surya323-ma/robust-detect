import glob
import json
import os

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from robustdetect.inference import ModelNotReady, predictor

BASE = os.path.dirname(__file__)
RESULTS_DIR = os.getenv("RESULTS_DIR", "results")
MAX_IMAGE_BYTES = 10 * 1024 * 1024

app = FastAPI(title="RobustDetect", version="1.0.0")
app.mount("/static", StaticFiles(directory=os.path.join(BASE, "static")), name="static")


class TextIn(BaseModel):
    text: str = Field(min_length=10, max_length=5000)
    eps: float = Field(0.5, ge=0.0, le=2.0)
    typo_rate: float = Field(0.1, ge=0.0, le=0.5)


@app.exception_handler(ModelNotReady)
async def not_ready(_, exc: ModelNotReady):
    return JSONResponse(status_code=503, content={"detail": str(exc)})


@app.get("/")
def index():
    return FileResponse(os.path.join(BASE, "static", "index.html"))


@app.get("/api/health")
def health():
    return {"ok": True, **predictor.status()}


@app.post("/api/analyze/image")
async def analyze_image(file: UploadFile = File(...), eps: float = Form(4.0), steps: int = Form(10)):
    if not (file.content_type or "").startswith("image/"):
        raise HTTPException(400, "Upload an image file (JPEG, PNG or WebP).")
    data = await file.read()
    if len(data) > MAX_IMAGE_BYTES:
        raise HTTPException(413, "Image is larger than 10 MB.")
    if not (0 <= eps <= 16) or not (1 <= steps <= 40):
        raise HTTPException(422, "eps must be 0-16 (in /255 units) and steps 1-40.")
    try:
        return predictor.analyze_image(data, eps, steps)
    except ModelNotReady:
        raise
    except Exception as e:  # corrupt image etc.
        raise HTTPException(400, f"Could not analyse this image: {e}")


@app.post("/api/analyze/text")
def analyze_text(body: TextIn):
    return predictor.analyze_text(body.text, body.eps, body.typo_rate)


@app.get("/api/report")
def report():
    """Latest evaluation artefacts written by the CLI (robustness curves, cross-dataset matrix)."""
    out = {}
    for p in glob.glob(os.path.join(RESULTS_DIR, "*.json")):
        name = os.path.splitext(os.path.basename(p))[0]
        if name.endswith("_history"):
            continue
        with open(p, encoding="utf-8") as f:
            out[name] = json.load(f)
    return out
