import os
from pathlib import Path
from typing import Literal

import polars as pl
from torch.utils.data import Dataset
from torchcodec.decoders import decode_image

DATASET_DIR = Path(os.environ.get("DATASET_DIR", "dataset_resized"))


class Adam3DDataset(Dataset):
    def __init__(
        self, split: Literal["train", "test", "val"] = "train", transform=None
    ):
        self.df = pl.read_csv(DATASET_DIR / f"{split}.csv")
        self.rows = self.df.to_dicts()
        self.transform = transform

        self.parameter_columns = [
            col for col in self.df.columns if col not in "img_path"
        ]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]

        image = decode_image(row["img_path"])
        if self.transform is not None:
            image = self.transform(image)

        parameters = {col: row[col] for col in self.parameter_columns}

        return image, parameters
