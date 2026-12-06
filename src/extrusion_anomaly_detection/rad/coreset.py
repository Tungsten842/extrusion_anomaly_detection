import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from extrusion_anomaly_detection.data.dataset import Adam3DDataset
from extrusion_anomaly_detection.rad import CORESET_DIR
from extrusion_anomaly_detection.rad.bank import CoresetBank
from extrusion_anomaly_detection.rad.memory_bank import BATCH_SIZE, make_loader
from extrusion_anomaly_detection.rad.model import FeatureExtractor

CORESET_RATIO = 0.1
PROJ_DIM = 128
SEED = 0
NORM_CHUNK = 1 << 20


def random_projection(dim_in, dim_out=PROJ_DIM, seed=SEED):
    """Fixed Gaussian projection [dim_in, dim_out] (Johnson-Lindenstrauss)."""
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(dim_in, dim_out, generator=generator) / math.sqrt(dim_out)


def greedy_k_center(points, m, seed=SEED):
    """Greedy k-center (farthest point) selection of m rows of points [M, d].

    Starts from a random point and keeps, for every point, the squared distance
    to its nearest selected center; each step picks the point farthest from the
    selected set. Runs on the device of `points`. Returns idx [m] (cpu, int64).
    """
    n = points.shape[0]
    m = min(m, n)
    device = points.device

    generator = torch.Generator().manual_seed(seed)
    current = torch.randint(n, (1,), generator=generator).to(device)[0]

    # in chunks: a full fp32 copy of 5M projected patches would take 2.6 GB
    sq_norms = torch.cat(
        [c.float().pow(2).sum(dim=1) for c in points.split(NORM_CHUNK)]
    )
    min_dist = torch.full((n,), math.inf, device=device)
    selected = torch.empty(m, dtype=torch.long, device=device)

    for t in tqdm(range(m), desc="k-center", leave=False):
        selected[t] = current
        dots = (points @ points[current]).float()
        dist = sq_norms + sq_norms[current] - 2 * dots
        min_dist = torch.minimum(min_dist, dist)
        # selected points can never be picked again, even with duplicate vectors
        min_dist[current] = -1.0
        current = min_dist.argmax()

    return selected.cpu()


def build_coreset(
    dataset,
    extractor,
    out_dir,
    ratio=CORESET_RATIO,
    proj_dim=PROJ_DIM,
    seed=SEED,
    batch_size=BATCH_SIZE,
):
    """Select a k-center coreset of the patches of every layer, straight from
    the images: the full memory bank is never written.

    Pass 1 runs the backbone over `dataset` and keeps the [CLS] tokens and the
    randomly projected patches of every layer on the device. The selection runs
    on the projections; pass 2 runs the backbone again and keeps only the
    original vectors of the selected patches. For each layer this writes
    coreset_l{layer}.npy [m, D] fp16 and coreset_l{layer}_pos.npy [m, 3]
    (image, h, w). The [CLS] bank is kept whole, so global retrieval is unchanged.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = next(extractor.parameters()).device
    loader = make_loader(dataset, extractor, batch_size)
    n_images = len(dataset)
    dim = extractor.hidden_size
    layers = extractor.layers
    projection = random_projection(dim, proj_dim, seed).to(device)
    timings = {}

    # 1. [CLS] + projected patches of every layer
    start_time = time.perf_counter()
    cls_bank = torch.empty(n_images, dim)
    projected = {}
    offset = 0
    for pixel_values, _ in tqdm(loader, desc="coreset pass 1/2"):
        cls, patches = extractor.extract(pixel_values)
        b = cls.shape[0]
        if not projected:
            grid_h, grid_w = patches[layers[0]].shape[1:3]
            per_image = grid_h * grid_w
            n_patches = n_images * per_image
            for layer in layers:
                projected[layer] = torch.empty(
                    n_patches, proj_dim, dtype=torch.float16, device=device
                )
        cls_bank[offset : offset + b] = cls.cpu()
        rows = slice(offset * per_image, (offset + b) * per_image)
        for layer, feats in patches.items():
            # rounded to fp16 first: the coreset stores fp16 vectors
            flat = feats.half().float().reshape(-1, dim)
            projected[layer][rows] = (flat @ projection).half()
        offset += b
    timings["pass1"] = time.perf_counter() - start_time

    # 2. select the coreset on the projected patches
    m = max(1, round(n_patches * ratio))
    selected = {}
    for layer in layers:
        start_time = time.perf_counter()
        selected[layer] = greedy_k_center(projected.pop(layer), m, seed).sort().values
        timings[f"k-center l{layer}"] = time.perf_counter() - start_time

    # 3. gather the original vectors of the selected patches
    start_time = time.perf_counter()
    vectors = {layer: torch.empty(m, dim, dtype=torch.float16) for layer in layers}
    filled = dict.fromkeys(layers, 0)
    offset = 0
    for pixel_values, _ in tqdm(loader, desc="coreset pass 2/2"):
        _, patches = extractor.extract(pixel_values)
        b = pixel_values.shape[0]
        lo_patch, hi_patch = offset * per_image, (offset + b) * per_image
        for layer, feats in patches.items():
            sel = selected[layer]
            lo, hi = torch.searchsorted(
                sel, torch.tensor([lo_patch, hi_patch])
            ).tolist()
            if lo < hi:
                flat = feats.half().reshape(-1, dim).cpu()
                vectors[layer][filled[layer] : filled[layer] + hi - lo] = flat[
                    sel[lo:hi] - lo_patch
                ]
                filled[layer] += hi - lo
        offset += b
    timings["pass2"] = time.perf_counter() - start_time

    for layer in layers:
        sel = selected[layer]
        rest = sel % per_image
        positions = torch.stack(
            [sel // per_image, rest // grid_w, rest % grid_w], dim=1
        )
        np.save(out_dir / f"coreset_l{layer}.npy", vectors[layer].numpy())
        np.save(out_dir / f"coreset_l{layer}_pos.npy", positions.int().numpy())
    np.save(out_dir / "cls.npy", cls_bank.numpy())

    meta = {
        "model_id": extractor.model_id,
        "layers": list(layers),
        "grid": [grid_h, grid_w],
        "dim": dim,
        "recentered": True,
        "n_images": n_images,
        "ratio": ratio,
        "proj_dim": proj_dim,
        "seed": seed,
        "batch_size": batch_size,
        "n_patches": n_patches,
        "n_coreset": m,
        "build_seconds": timings,
        "img_paths": [row["img_path"] for row in dataset.rows],
    }
    with open(out_dir / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    return CoresetBank.open(out_dir)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=CORESET_DIR)
    parser.add_argument("--ratio", type=float, default=CORESET_RATIO)
    parser.add_argument("--proj-dim", type=int, default=PROJ_DIM)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    extractor = FeatureExtractor(dtype=dtype).to(device)
    coreset = build_coreset(
        Adam3DDataset("train"),
        extractor,
        args.out,
        args.ratio,
        args.proj_dim,
        args.seed,
        args.batch_size,
    )

    size_mb = sum(f.stat().st_size for f in args.out.iterdir()) / 2**20
    print(
        f"coreset {coreset.meta['n_coreset']} / {coreset.meta['n_patches']} patches "
        f"per layer, {size_mb:.0f} MB in {args.out}"
    )
    for step, seconds in coreset.meta["build_seconds"].items():
        print(f"{step}: {seconds:.0f} s")


if __name__ == "__main__":
    main()
