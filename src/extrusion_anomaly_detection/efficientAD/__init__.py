from pathlib import Path

MODELS_DIR = Path("models") / "efficientad"
TEACHER_WEIGHTS = MODELS_DIR / "teacher_small.pth"
MODEL_PATH = MODELS_DIR / "efficientad.pth"
# ImageNet images for L_penalty, downloaded by download_imagenette.py
IMAGENETTE_DIR = Path("imagenette")
