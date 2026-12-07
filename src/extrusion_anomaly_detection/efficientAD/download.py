import hashlib

import httpx
from torchvision.datasets import Imagenette

from extrusion_anomaly_detection.efficientAD import (
    IMAGENETTE_DIR,
    MODELS_DIR,
    TEACHER_WEIGHTS,
)

# Pretrained EfficientAD-S teacher (distilled from WideResNet-101 on ImageNet).
# The paper authors did not release weights: this file comes from the public
# reproduction github.com/nelson1425/EfficientAD
TEACHER_URL = "https://github.com/nelson1425/EfficientAD/raw/main/models/teacher_small.pth"
TEACHER_SHA256 = "b98a6a139087a0d743783ee59f367f0284af6003eb1a5fed0ce92bd9c0acd337"


def download_teacher():
    if TEACHER_WEIGHTS.exists():
        print(f"{TEACHER_WEIGHTS} already exists")
        return
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    response = httpx.get(TEACHER_URL, follow_redirects=True, timeout=60)
    response.raise_for_status()
    if hashlib.sha256(response.content).hexdigest() != TEACHER_SHA256:
        raise RuntimeError(f"Checksum mismatch for {TEACHER_URL}")
    TEACHER_WEIGHTS.write_bytes(response.content)
    print(f"Saved {TEACHER_WEIGHTS}")


def download_imagenette():
    # Imagenette: 10 ImageNet classes, ~9 500 training images, used by train.py
    # for L_penalty. 320 px version (~330 MB) instead of the full one (~1.5 GB).
    # Skipped by torchvision if already downloaded.
    Imagenette(IMAGENETTE_DIR, split="train", size="320px", download=True)
    print(f"Imagenette ready in {IMAGENETTE_DIR}")


def main():
    download_teacher()
    download_imagenette()


if __name__ == "__main__":
    main()
