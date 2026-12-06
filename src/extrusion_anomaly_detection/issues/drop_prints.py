import argparse
from pathlib import Path

import polars as pl

DATA_DIR = Path("dataset_resized")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("prints", nargs="+")
    args = parser.parse_args()

    out_dir = DATA_DIR / ("without_" + "_".join(args.prints))
    out_dir.mkdir(parents=True, exist_ok=True)

    for split in ("train", "val", "test"):
        df = pl.read_csv(DATA_DIR / f"{split}.csv")
        kept = df.filter(~pl.col("object").is_in(args.prints))
        kept.write_csv(out_dir / f"{split}.csv")

        n_normal = (kept["label"] == 0).sum()
        n_anomalous = (kept["label"] == 1).sum()
        print(
            f"{split:5s}: dropped {df.height - kept.height:3d} images, "
            f"kept {n_normal} normal + {n_anomalous} anomalous"
        )
    print(f"written to {out_dir}/")


if __name__ == "__main__":
    main()
