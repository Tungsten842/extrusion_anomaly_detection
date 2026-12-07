from pathlib import Path

MODELS_DIR = Path("models")
TEACHER_WEIGHTS = MODELS_DIR / "teacher_small.pth"
MODEL_PATH = MODELS_DIR / "efficientad.pth"
# ImageNet images for L_penalty, downloaded by download.py
IMAGENETTE_DIR = MODELS_DIR / "imagenette"
