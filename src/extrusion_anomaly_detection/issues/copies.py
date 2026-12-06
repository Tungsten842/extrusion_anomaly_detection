from pathlib import Path

import polars as pl
import torch
from torchcodec.decoders import decode_image
from torchvision.io import write_png
from torchvision.transforms.v2 import functional as TF
from torchvision.utils import make_grid

from extrusion_anomaly_detection.data.preprocess_dataset import parse_metadata

RAW_DIR = Path("dataset")
RESULTS_DIR = Path("results") / "issues"
PARTS = ("4m1", "4m2", "gripper_open", "gripper_closed")
VIEW = "000"
THUMBNAIL = 256


def main():
    img_paths = sorted(str(p) for p in RAW_DIR.glob("*/*/*/rgb/*.png"))
    normals = parse_metadata(img_paths).filter(
        (pl.col("label") == 0) & (pl.col("copy") != "X")
    )

    print("mean brightness (0-255) of the normal copies, view", VIEW)
    for part in normals["part"].unique().sort():
        line = []
        for copy in ("A", "B", "C", "D"):
            hit = normals.filter(
                (pl.col("part") == part)
                & (pl.col("copy") == copy)
                & pl.col("img_path").str.ends_with(f"/{VIEW}_{copy}.png")
            )
            if hit.height:
                brightness = decode_image(hit["img_path"][0]).float().mean().item()
                line.append(f"{copy} {brightness:5.1f}")
        print(f"{part:15s}", "  ".join(line))

    thumbnails = []
    for part in PARTS:
        for copy in ("A", "B", "C", "D"):
            hit = normals.filter(
                (pl.col("part") == part)
                & (pl.col("copy") == copy)
                & pl.col("img_path").str.ends_with(f"/{VIEW}_{copy}.png")
            )
            image = decode_image(hit["img_path"][0])
            thumbnails.append(TF.resize(image, [THUMBNAIL, THUMBNAIL]))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    grid = make_grid(torch.stack(thumbnails), nrow=4, padding=4, pad_value=255)
    write_png(grid, str(RESULTS_DIR / "copies.png"))
    print(f"saved {RESULTS_DIR / 'copies.png'}: rows {', '.join(PARTS)}, columns A-D")


if __name__ == "__main__":
    main()
