import json
from pathlib import Path

import numpy as np
import torch

from extrusion_anomaly_detection.rad import BANK_DIR, CORESET_DIR


class MemoryBank:
    def __init__(self, directory, meta, cls, patches):
        self.directory = Path(directory)
        self.meta = meta
        self.layers = tuple(meta["layers"])
        self._cls = cls
        self._patches = patches

    @classmethod
    def open(cls, directory):
        directory = Path(directory)
        with open(directory / "meta.json") as f:
            meta = json.load(f)

        cls_bank = torch.from_numpy(np.load(directory / "cls.npy"))
        patches = {
            layer: np.load(directory / f"patch_l{layer}.npy", mmap_mode="r")
            for layer in meta["layers"]
        }
        return cls(directory, meta, cls_bank, patches)

    @property
    def cls(self):
        return self._cls

    @property
    def n_images(self):
        return self.meta["n_images"]

    def get_patches(self, layer, idx):
        """Read the patches of images `idx` for one layer: fp16 [K, H, W, D].

        Rows are read with plain file reads instead of memmap fancy indexing:
        page-fault driven memmap reads are ~3x slower once the bank no longer
        fits in the page cache.
        """
        memmap = self._patches[layer]
        row_shape = memmap.shape[1:]
        row_bytes = memmap[0].nbytes

        idx = np.asarray(idx)
        out = np.empty((len(idx), *row_shape), dtype=memmap.dtype)

        # sorted reads are sequential on disk; each row goes to its requested slot
        with open(memmap.filename, "rb", buffering=0) as f:
            for slot in np.argsort(idx, kind="stable"):
                f.seek(memmap.offset + int(idx[slot]) * row_bytes)
                f.readinto(memoryview(out[slot]).cast("B"))

        return torch.from_numpy(out)


class CoresetBank:
    """Coreset of patch vectors with their (image, h, w) positions.

    Same [CLS] interface as MemoryBank; patches are read with get_coreset().
    """

    def __init__(self, directory, meta, cls, vectors, positions):
        self.directory = Path(directory)
        self.meta = meta
        self.layers = tuple(meta["layers"])
        self._cls = cls
        self._vectors = vectors
        self._positions = positions

    @classmethod
    def open(cls, directory):
        directory = Path(directory)
        with open(directory / "meta.json") as f:
            meta = json.load(f)

        cls_bank = torch.from_numpy(np.load(directory / "cls.npy"))
        vectors, positions = {}, {}
        for layer in meta["layers"]:
            vectors[layer] = torch.from_numpy(
                np.load(directory / f"coreset_l{layer}.npy")
            )
            positions[layer] = torch.from_numpy(
                np.load(directory / f"coreset_l{layer}_pos.npy")
            ).long()
        return cls(directory, meta, cls_bank, vectors, positions)

    @property
    def cls(self):
        return self._cls

    @property
    def n_images(self):
        return self.meta["n_images"]

    def get_coreset(self, layer):
        """(vectors fp16 [m, D], positions int64 [m, 3] as (image, h, w))."""
        return self._vectors[layer], self._positions[layer]


def open_bank(coreset=False, bank_dir=None):
    """Open the coreset or the full memory bank, from bank_dir or the default path."""
    if coreset:
        return CoresetBank.open(bank_dir or CORESET_DIR)
    return MemoryBank.open(bank_dir or BANK_DIR)
