"""Download model checkpoints on container start if they are missing (stdlib only).

IMAGE_CKPT_URL -> a .pt file            saved to $IMAGE_CKPT
TEXT_CKPT_URL  -> a .zip of the folder  extracted into $TEXT_CKPT
Use a GitHub Release asset or any direct link. Skips quietly when nothing is configured.
"""
import io
import os
import urllib.request
import zipfile


def get(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=120) as r:
        return r.read()


def main():
    img_path = os.getenv("IMAGE_CKPT", "checkpoints/image.pt")
    txt_dir = os.getenv("TEXT_CKPT", "checkpoints/text")
    img_url, txt_url = os.getenv("IMAGE_CKPT_URL"), os.getenv("TEXT_CKPT_URL")

    if img_url and not os.path.exists(img_path):
        os.makedirs(os.path.dirname(img_path) or ".", exist_ok=True)
        print("fetching image checkpoint ...")
        with open(img_path, "wb") as f:
            f.write(get(img_url))
    if txt_url and not os.path.isdir(txt_dir):
        os.makedirs(txt_dir, exist_ok=True)
        print("fetching text checkpoint ...")
        zipfile.ZipFile(io.BytesIO(get(txt_url))).extractall(txt_dir)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:  # the app still starts and reports 503 for missing models
        print("checkpoint fetch failed:", e)
