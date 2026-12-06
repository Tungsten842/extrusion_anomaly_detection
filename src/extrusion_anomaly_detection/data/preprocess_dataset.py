from pathlib import Path

import polars as pl
from torchcodec.decoders import decode_image
from torchcodec.encoders import JpegEncoder
from torchvision.transforms import v2
from tqdm import tqdm

EXCLUDED_OBJECTS = ["4m1_good_C"]


def process_image(img_path, output_path, transform):
    image = decode_image(img_path)

    image = transform(image)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    JpegEncoder(image).to_file(
        output_path,
        quality=99,
    )


def parse_metadata(img_paths):
    """Metadata from paths <part>/<split>/<good|defect>/rgb/<n>[_<copy>].png

    copy is the letter (A-D) of the printed copy, "X" when the name has none.
    """
    path_parts = pl.col("img_path").str.split("/")
    return (
        pl.DataFrame({"img_path": img_paths})
        .with_columns(
            path_parts.list.get(-5).alias("part"),
            path_parts.list.get(-3).alias("defect"),
            pl.col("img_path")
            .str.extract(r"_([A-Z])\.png$")
            .fill_null("X")
            .alias("copy"),
        )
        .with_columns(
            (pl.col("defect") != "good").cast(pl.Int8).alias("label"),
            pl.concat_str("part", "defect", "copy", separator="_").alias("object"),
        )
    )


def assign_splits(df, seed):
    # An object is a physical print: a normal copy (A-D) of a part, or a defective
    # print. Normals: per part one copy to val, one to test, the others to train.
    # Defective: per defect type half of the objects to val, half to test.
    objects = (
        df.select("object", "part", "defect", "label")
        .unique()
        .sort("object")
        .sample(fraction=1.0, shuffle=True, seed=seed)
    )

    is_normal = pl.col("label") == 0
    group = pl.when(is_normal).then(pl.col("part")).otherwise(pl.col("defect"))
    i = pl.int_range(pl.len()).over(group)

    split = (
        pl.when(is_normal & (i == 0))
        .then(pl.lit("val"))
        .when(is_normal & (i == 1))
        .then(pl.lit("test"))
        .when(is_normal)
        .then(pl.lit("train"))
        .when(i % 2 == 0)
        .then(pl.lit("val"))
        .otherwise(pl.lit("test"))
    )

    objects = objects.with_columns(split.alias("split"))
    return df.join(
        objects.select("object", "split"), on="object", maintain_order="left"
    )


def make_split(df, split, n_normal, n_anomalies_per_class, seed=0):
    # rank the photos of each object at random and take the lowest ranks first,
    # so every object gets about the same number of photos
    split_df = (
        df.filter(pl.col("split") == split)
        .sample(fraction=1.0, shuffle=True, seed=seed)
        .with_columns(pl.int_range(pl.len()).over("object").alias("rank"))
        .sort("rank", maintain_order=True)
    )

    normal = split_df.filter(pl.col("label") == 0).head(n_normal)

    defective = split_df.filter(pl.col("label") == 1)
    anomalies = pl.concat(
        [
            defective.filter(pl.col("defect") == defect).head(n_anomalies_per_class)
            for defect in defective["defect"].unique().sort()
        ]
    )

    return (
        pl.concat([normal, anomalies])
        .drop("rank")
        .sample(fraction=1.0, shuffle=True, seed=seed)
    )


def main():
    raw_dir = Path("dataset")
    output_dir = Path("dataset_resized")
    output_dir.mkdir(parents=True, exist_ok=True)

    seed = 0

    transform = v2.Compose(
        [
            v2.Resize(size=512),
            v2.CenterCrop(size=512),
        ]
    )

    img_paths = sorted(str(p) for p in raw_dir.glob("*/*/*/rgb/*.png"))
    df = parse_metadata(img_paths)

    # a few normal images have no copy letter, so their object is unknown
    df = df.filter((pl.col("label") == 1) | (pl.col("copy") != "X"))
    df = df.filter(~pl.col("object").is_in(EXCLUDED_OBJECTS))

    df = assign_splits(df, seed)

    # 6 types of anomalies, so 6 * 4 = 24 anomalies in val and test,
    # and 216 normals, so 90% normal and 10% anomalies
    train_df = df.filter(pl.col("split") == "train")
    val_df = make_split(df, "val", 216, 4, seed)
    test_df = make_split(df, "test", 216, 4, seed)

    splits = {
        "train": train_df,
        "val": val_df,
        "test": test_df,
    }

    for split, split_df in splits.items():
        output_paths = [
            output_dir / split / Path(img_path).relative_to(raw_dir).with_suffix(".jpg")
            for img_path in split_df["img_path"]
        ]

        for img_path, output_path in zip(
            tqdm(split_df["img_path"], desc=split), output_paths
        ):
            process_image(img_path, output_path, transform)

        split_df.with_columns(
            pl.Series("img_path", [str(p) for p in output_paths])
        ).select("img_path", "part", "defect", "object", "label").write_csv(
            output_dir / f"{split}.csv"
        )


if __name__ == "__main__":
    main()
