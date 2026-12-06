from pathlib import Path

import polars as pl
from torchvision.transforms import v2
from tqdm import tqdm

from extrusion_anomaly_detection.data.preprocess_dataset import (
    EXCLUDED_OBJECTS,
    parse_metadata,
    process_image,
)

RAW_DIR = Path("dataset")
OUT_DIR = Path("dataset_resized") / "kfold"
N_FOLDS = 4
SEED = 0


def assign_normal_folds(objects):
    rows = []
    normals = objects.filter(pl.col("label") == 0)
    for part in normals["part"].unique().sort():
        prints = normals.filter(pl.col("part") == part).sort("copy")["object"]
        n = len(prints)
        for fold in range(N_FOLDS):
            for i, name in enumerate(prints):
                if i == fold % n:
                    split = "test"
                elif i == (fold + 1) % n:
                    split = "val"
                else:
                    split = "train"
                rows.append({"object": name, "fold": fold, "split": split})
    return rows


def assign_anomaly_folds(objects):
    rows = []
    defective = objects.filter(pl.col("label") == 1)
    for defect in defective["defect"].unique().sort():
        prints = (
            defective.filter(pl.col("defect") == defect)
            .sort("object")
            .sample(fraction=1.0, shuffle=True, seed=SEED)["object"]
        )
        for i, name in enumerate(prints):
            group = i % N_FOLDS
            for fold in range(N_FOLDS):
                in_test = group in (fold, (fold + 1) % N_FOLDS)
                rows.append(
                    {
                        "object": name,
                        "fold": fold,
                        "split": "test" if in_test else "val",
                    }
                )
    return rows


def main():
    img_paths = sorted(str(p) for p in RAW_DIR.glob("*/*/*/rgb/*.png"))
    df = parse_metadata(img_paths)

    df = df.filter((pl.col("label") == 1) | (pl.col("copy") != "X"))
    df = df.filter(~pl.col("object").is_in(EXCLUDED_OBJECTS))

    objects = df.select("object", "part", "defect", "copy", "label").unique()
    folds = pl.DataFrame(assign_normal_folds(objects) + assign_anomaly_folds(objects))

    transform = v2.Compose([v2.Resize(size=512), v2.CenterCrop(size=512)])
    resized = []
    for img_path in tqdm(df["img_path"], desc="resize"):
        out = (
            OUT_DIR / "images" / Path(img_path).relative_to(RAW_DIR).with_suffix(".jpg")
        )
        if not out.exists():
            process_image(img_path, out, transform)
        resized.append(str(out))
    df = df.with_columns(pl.Series("img_path", resized))

    for fold in range(N_FOLDS):
        fold_df = df.join(folds.filter(pl.col("fold") == fold), on="object")
        fold_dir = OUT_DIR / f"fold{fold}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        for split in ("train", "val", "test"):
            split_df = fold_df.filter(pl.col("split") == split).sample(
                fraction=1.0, shuffle=True, seed=SEED
            )
            split_df.select("img_path", "part", "defect", "object", "label").write_csv(
                fold_dir / f"{split}.csv"
            )
            n_normal = (split_df["label"] == 0).sum()
            n_anomalous = (split_df["label"] == 1).sum()
            print(
                f"fold {fold} {split:5s}: {n_normal:4d} normal, "
                f"{n_anomalous:4d} anomalous images, "
                f"{split_df['object'].n_unique()} prints"
            )


if __name__ == "__main__":
    main()
