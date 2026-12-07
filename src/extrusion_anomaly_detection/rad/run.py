import argparse
import json
import time
from pathlib import Path

import torch

from extrusion_anomaly_detection.data.dataset import Adam3DDataset
from extrusion_anomaly_detection.evaluation.evaluation import evaluate
from extrusion_anomaly_detection.rad import RESULTS_DIR
from extrusion_anomaly_detection.rad.memory_bank import make_loader
from extrusion_anomaly_detection.rad.model import RADModel
from extrusion_anomaly_detection.rad.scoring import POOL, RHO, K


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--bank", type=Path, default=None)
    parser.add_argument("--coreset", action="store_true")
    parser.add_argument("--k", type=int, default=K)
    parser.add_argument("--rho", type=int, default=RHO)
    parser.add_argument("--pool", choices=["top1", "top5", "max", "mean"], default=POOL)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    model = RADModel(
        coreset=args.coreset,
        dtype=dtype,
        bank_dir=args.bank,
        k=args.k,
        rho=args.rho,
        pool=args.pool,
    ).to(device)

    # a bank built on another split could contain val/test images
    bank = model.scorer.bank
    if bank.meta["img_paths"] != Adam3DDataset("train").df["img_path"].to_list():
        raise SystemExit(
            f"{bank.directory} was built on a different train split: rebuild it"
        )

    dataset = Adam3DDataset(args.split)
    loader = make_loader(dataset, model.extractor)

    start = time.perf_counter()
    metrics = evaluate(model, loader, device)
    if device == "cuda":
        torch.cuda.synchronize()
    ms_per_image = (time.perf_counter() - start) * 1000 / len(dataset)

    scorer = model.scorer
    run_info = {
        "split": args.split,
        "bank": str(bank.directory),
        "coreset": args.coreset,
        "coreset_ratio": bank.meta.get("ratio"),
        "n_bank_images": bank.n_images,
        "n_images": len(dataset),
        "model_id": bank.meta["model_id"],
        "layers": bank.meta["layers"],
        "k": args.k,
        "rho": args.rho,
        "pool": args.pool,
        "device": device,
        "ms_per_image": ms_per_image,
        "coreset_fallback_fraction": (
            scorer.n_fallback / scorer.n_patches if args.coreset else None
        ),
        "peak_vram_mb": (
            torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else None
        ),
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    suffix = "_coreset" if args.coreset else ""
    with open(RESULTS_DIR / f"metrics_{args.split}{suffix}.json", "w") as f:
        json.dump(metrics, f, indent=2)
    with open(RESULTS_DIR / f"run_{args.split}{suffix}.json", "w") as f:
        json.dump(run_info, f, indent=2)

    print(json.dumps({**run_info, "metrics": metrics}, indent=2))


if __name__ == "__main__":
    main()
