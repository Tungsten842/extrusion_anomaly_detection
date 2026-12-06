from pathlib import Path

import numpy as np
import polars as pl
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from extrusion_anomaly_detection.data.dataset import Adam3DDataset
from extrusion_anomaly_detection.issues.kfold import N_FOLDS
from extrusion_anomaly_detection.issues.metrics import ap_at_prevalence, collect_scores
from extrusion_anomaly_detection.rad.memory_bank import build_memory_bank, make_loader
from extrusion_anomaly_detection.rad.model import FeatureExtractor, RADModel

BANK_DIR = Path("models") / "issues" / "rad_bank"
RESULTS_DIR = Path("results") / "issues"


def run_fold(fold, device, dtype):
    extractor = FeatureExtractor(dtype=dtype).to(device)
    build_memory_bank(Adam3DDataset(f"kfold/fold{fold}/train"), extractor, BANK_DIR)
    del extractor

    model = RADModel(dtype=dtype, bank_dir=BANK_DIR).to(device)
    loader = make_loader(Adam3DDataset(f"kfold/fold{fold}/test"), model.extractor)
    scores, labels, _, objects = collect_scores(model, loader, device)

    ap10, ap10_std = ap_at_prevalence(labels, scores)

    median_anomaly = np.median(scores[labels == 1])
    normal = labels == 0
    share_above = (
        pl.DataFrame(
            {"object": objects[normal], "above": scores[normal] > median_anomaly}
        )
        .group_by("object")
        .agg(pl.col("above").mean())
        .filter(pl.col("above") > 0.5)
        .sort("above", descending=True)
    )

    return {
        "fold": fold,
        "auroc": roc_auc_score(labels, scores),
        "ap": average_precision_score(labels, scores),
        "ap10": ap10,
        "ap10_std": ap10_std,
        "normal_prints_above_median_anomaly": ", ".join(share_above["object"]),
    }


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    rows = [run_fold(fold, device, dtype) for fold in range(N_FOLDS)]
    table = pl.DataFrame(rows)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    table.write_csv(RESULTS_DIR / "rad_kfold.csv")

    with pl.Config(tbl_cols=10, fmt_str_lengths=120, float_precision=3):
        print(table)
    for name in ("auroc", "ap", "ap10"):
        print(f"{name}: {table[name].mean():.3f} +- {table[name].std():.3f}")


if __name__ == "__main__":
    main()
