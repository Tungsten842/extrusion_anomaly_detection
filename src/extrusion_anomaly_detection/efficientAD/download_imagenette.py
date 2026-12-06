from torchvision.datasets import Imagenette

from extrusion_anomaly_detection.efficientAD import IMAGENETTE_DIR


def main():
    # Imagenette: 10 ImageNet classes, ~9 500 training images, used by train.py
    # for L_penalty. 320 px version (~330 MB) instead of the full one (~1.5 GB).
    Imagenette(IMAGENETTE_DIR, split="train", size="320px", download=True)
    print(f"Imagenette ready in {IMAGENETTE_DIR}")


if __name__ == "__main__":
    main()
