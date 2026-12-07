FROM python:3.11-slim
WORKDIR /srv
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 HF_HOME=/srv/.cache/hf TORCH_HOME=/srv/.cache/torch
COPY requirements.txt .
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
COPY . .
RUN useradd -m app && mkdir -p checkpoints results .cache && chown -R app /srv
USER app
ENV IMAGE_CKPT=checkpoints/image.pt TEXT_CKPT=checkpoints/text RESULTS_DIR=results
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s \
  CMD python -c "import urllib.request,os;urllib.request.urlopen('http://localhost:%s/api/health'%os.getenv('PORT','8000'))"
CMD ["sh", "-c", "python scripts/fetch_checkpoints.py && uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
