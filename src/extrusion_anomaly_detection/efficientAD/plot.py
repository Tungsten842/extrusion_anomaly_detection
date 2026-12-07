import matplotlib
import polars as pl

matplotlib.use("Agg")  # no window: the plot is only saved to a file
import matplotlib.pyplot as plt  # noqa: E402

from extrusion_anomaly_detection.efficientAD import MODELS_DIR  # noqa: E402

# val has 216 normals and 24 anomalies: a random detector gets AP 24 / 240 = 0.10
RANDOM_AP = 0.10
RANDOM_AUROC = 0.5


def plot_val_metrics(val_metrics, path):
    """Validation AP and AUROC per epoch, with the random baseline (dashed)
    and the best-AP epoch, whose model is saved (dotted)."""
    best_epoch = val_metrics["epoch"][val_metrics["ap"].arg_max()]
    last_epoch = val_metrics["epoch"].max()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, metric, random in zip(axes, ["ap", "auroc"], [RANDOM_AP, RANDOM_AUROC]):
        ax.plot(val_metrics["epoch"], val_metrics[metric], marker="o", markersize=3)
        ax.axhline(random, color="gray", linestyle="--", label=f"random {random}")
        ax.axvline(best_epoch, color="gray", linestyle=":", label=f"best epoch {best_epoch}")
        ax.set_title(f"val {metric.upper()}")
        ax.set_xlabel("epoch")
        # epochs are whole numbers from 1: every epoch labelled in short runs,
        # every few epochs in long ones (about 90 epochs in 70 000 iterations)
        ax.set_xticks(range(1, last_epoch + 1, max(1, last_epoch // 15)))
        ax.set_xlim(0.5, last_epoch + 0.5)
        ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    # plot of the last run, e.g. one started before train.py saved the plot itself
    val_metrics = pl.read_csv(MODELS_DIR / "val_metrics.csv")
    plot_val_metrics(val_metrics, MODELS_DIR / "val_curves.png")
    print(f"Saved {MODELS_DIR / 'val_curves.png'}")


if __name__ == "__main__":
    main()
