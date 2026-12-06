import random
from functools import partial

import numpy as np
import polars as pl
import torch
from torch.optim import Adam
from torch.optim.lr_scheduler import MultiStepLR
from torch.utils.data import DataLoader, default_collate
from torchvision.datasets import Imagenette
from torchvision.transforms import v2
from torchvision.transforms.v2 import functional as TF
from tqdm import tqdm

from extrusion_anomaly_detection.data.dataset import Adam3DDataset
from extrusion_anomaly_detection.efficientAD import (
    IMAGENETTE_DIR,
    MODEL_PATH,
    MODELS_DIR,
    TEACHER_WEIGHTS,
)
from extrusion_anomaly_detection.efficientAD.model import EfficientAD
from extrusion_anomaly_detection.evaluation.evaluation import evaluate

# Values from the paper, Appendix A
IMAGE_SIZE = 256  # p. 14, "We resize each input image to 256 x 256"
IMAGENET_MEAN = [0.485, 0.456, 0.406]  # p. 15, below Table 8
IMAGENET_STD = [0.229, 0.224, 0.225]
ITERATIONS = 70_000  # Algorithm 1, line 12
LR_DECAY_ITERATION = 66_500  # Algorithm 1, lines 40-42
SEED = 0
# stop when the validation AP has not improved for 10 epochs (~7 700 iterations)
PATIENCE = 10


def prepare(image):
    """uint8 [3, 512, 512] -> float [3, 256, 256] with values in [0, 1]."""
    image = TF.resize(image, [IMAGE_SIZE, IMAGE_SIZE])
    return TF.to_dtype(image, torch.float32, scale=True)


def normalize(image):
    """ImageNet normalization, applied right before the networks (p. 15)."""
    return TF.normalize(image, IMAGENET_MEAN, IMAGENET_STD)


def collate_fn(batch, normalized):
    images, params = zip(*batch)
    images = torch.stack([prepare(image) for image in images])
    if normalized:
        images = normalize(images)
    return images, default_collate(list(params))


def augment(image):
    """
    Random brightness, contrast or saturation, factor in [0.8, 1.2].
    Used only for the autoencoder .
    """
    adjust = random.choice(
        [TF.adjust_brightness, TF.adjust_contrast, TF.adjust_saturation]
    )
    return adjust(image, random.uniform(0.8, 1.2))


def hard_loss(teacher, student, quantile=0.999):
    """Mean of the 0.1% largest squared errors.

    The student learns only where it imitates the teacher worst.
    """
    distance = (teacher - student) ** 2
    d_hard = torch.quantile(distance, quantile)
    return distance[distance >= d_hard].mean()


def loop_forever(dataloader):
    """Endless stream of batches: training is counted in iterations, not epochs."""
    while True:
        yield from dataloader


class Trainer:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.model = EfficientAD()
        # Pretrained teacher weights (download_teacher.py fetches the file)
        weights = torch.load(TEACHER_WEIGHTS, map_location="cpu", weights_only=True)
        self.model.teacher.layers.load_state_dict(weights)
        self.model.to(self.device)
        self.model.train()

        # Only student and autoencoder are trained (Algorithm 1, line 11)
        params = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = Adam(params, lr=5e-5, weight_decay=1e-5)
        # lr 1e-4 -> 1e-5 after 66 500 iterations (Algorithm 1, lines 40-42)
        self.scheduler = MultiStepLR(
            self.optimizer, milestones=[LR_DECAY_ITERATION], gamma=0.1
        )

        # Training images stay in [0, 1]: the autoencoder augmentation must
        # happen before the normalization. Batch size 1 as in the paper (p. 14).
        self.train_dataloader = DataLoader(
            Adam3DDataset(),
            collate_fn=partial(collate_fn, normalized=False),
            batch_size=1,
            num_workers=1,
            # keep the worker alive between epochs (~90 epochs in 70 000 iterations)
            persistent_workers=True,
            shuffle=True,
        )

        # ImageNet images for L_penalty (Algorithm 1, lines 21-22).
        # Resize to 512, grayscale with p = 0.3 and center crop to 256 as in
        # the public reproduction (github.com/nelson1425/EfficientAD).
        penalty_transform = v2.Compose(
            [
                v2.ToImage(),
                v2.Resize([2 * IMAGE_SIZE, 2 * IMAGE_SIZE]),
                v2.RandomGrayscale(0.3),
                v2.CenterCrop(IMAGE_SIZE),
                v2.ToDtype(torch.float32, scale=True),
                v2.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )
        self.penalty_dataloader = DataLoader(
            Imagenette(
                IMAGENETTE_DIR, split="train", size="320px", transform=penalty_transform
            ),
            batch_size=1,
            num_workers=1,
            persistent_workers=True,
            shuffle=True,
        )

        # Validation (quantiles) and test (evaluate) get normalized images,
        # because they go straight into the model.
        normalized_collate = partial(collate_fn, normalized=True)
        self.val_dataloader = DataLoader(
            Adam3DDataset(split="val"),
            collate_fn=normalized_collate,
            batch_size=16,
            num_workers=1,
            # read at every epoch for the validation loss and AP
            persistent_workers=True,
        )
        self.eval_dataloader = DataLoader(
            Adam3DDataset(split="test"),
            collate_fn=normalized_collate,
            batch_size=16,
            num_workers=1,
        )

    @torch.no_grad()
    def compute_teacher_stats(self):
        """Channel mean and std of the teacher output (Algorithm 1, lines 3-10)."""
        total = torch.zeros(384, dtype=torch.float64, device=self.device)
        total_sq = torch.zeros_like(total)
        count = 0
        for image, _ in tqdm(self.train_dataloader, desc="teacher stats"):
            output = self.model.teacher(normalize(image.to(self.device))).double()
            total += output.sum(dim=(0, 2, 3))
            total_sq += (output**2).sum(dim=(0, 2, 3))
            count += output.numel() // output.shape[1]
        mean = total / count
        std = (total_sq / count - mean**2).sqrt()
        self.model.teacher_mean.copy_(mean.view(1, -1, 1, 1))
        self.model.teacher_std.copy_(std.view(1, -1, 1, 1))

    @torch.no_grad()
    def compute_quantiles(self):
        """0.9 and 0.995 quantiles of M_ST and M_AE on normal validation images."""
        self.model.eval()
        maps_st, maps_ae = [], []
        for image, parameters in tqdm(self.val_dataloader, desc="quantiles"):
            normal = parameters["label"] == 0
            map_st, map_ae = self.model.anomaly_maps(image[normal].to(self.device))
            maps_st.append(map_st.flatten().cpu())
            maps_ae.append(map_ae.flatten().cpu())
        # numpy: torch.quantile does not accept tensors this large
        q_st = np.quantile(torch.cat(maps_st).numpy(), [0.9, 0.995])
        q_ae = np.quantile(torch.cat(maps_ae).numpy(), [0.9, 0.995])
        self.model.q_st_start.fill_(q_st[0])
        self.model.q_st_end.fill_(q_st[1])
        self.model.q_ae_start.fill_(q_ae[0])
        self.model.q_ae_end.fill_(q_ae[1])

    def loss(self, image, augmented_image):
        """Loss of Algorithm 1 on ImageNet-normalized images."""
        # Student-teacher pair on the original image (lines 14-20);
        # L_penalty (lines 21-22) is added in fit()
        teacher, student_st, _, _ = self.model(image)
        loss_st = hard_loss(teacher, student_st)

        # Autoencoder-student pair on the augmented image (lines 23-37)
        teacher, _, student_ae, autoencoder = self.model(augmented_image)
        loss_ae = ((teacher - autoencoder) ** 2).mean()
        loss_stae = ((autoencoder - student_ae) ** 2).mean()

        return loss_st + loss_ae + loss_stae  # line 38

    def penalty(self, penalty_image):
        """L_penalty (Algorithm 1, lines 21-22): pushes the student output on
        ImageNet images towards 0, so the student does not learn to imitate
        the teacher on images that are not normal 3D-ADAM ones."""
        return (self.model.student(penalty_image)[:, :384] ** 2).mean()

    @torch.no_grad()
    def compute_val_loss(self):
        """Mean loss on the normal validation images, one image at a time as in
        training, without augmentation and without dropout."""
        self.model.eval()
        losses = []
        for image, parameters in self.val_dataloader:
            for normal_image in image[parameters["label"] == 0].to(self.device):
                normal_image = normal_image.unsqueeze(0)
                losses.append(self.loss(normal_image, normal_image).item())
        self.model.train()
        return sum(losses) / len(losses)

    def fit(self):
        self.compute_teacher_stats()
        MODELS_DIR.mkdir(parents=True, exist_ok=True)

        self.model.train()
        batches = loop_forever(self.train_dataloader)
        penalty_batches = loop_forever(self.penalty_dataloader)
        train_losses, val_metrics = [], []
        best_ap, best_epoch = -1.0, 0
        # batch size 1: one epoch = one pass over the 768 training images
        epoch_length = len(self.train_dataloader)
        pbar = tqdm(range(1, ITERATIONS + 1), desc="train")
        for iteration in pbar:
            image, _ = next(batches)
            image = image.to(self.device)

            penalty_image, _ = next(penalty_batches)
            penalty = self.penalty(penalty_image.to(self.device))
            loss = self.loss(normalize(image), normalize(augment(image))) + penalty
            loss.backward()
            self.optimizer.step()
            self.optimizer.zero_grad()
            self.scheduler.step()
            pbar.set_postfix(loss=f"{loss:.4f}")
            # loss includes the penalty, the validation loss does not
            train_losses.append(
                {"iteration": iteration, "loss": loss.item(), "penalty": penalty.item()}
            )

            if iteration % epoch_length == 0:
                epoch = iteration // epoch_length
                val_loss = self.compute_val_loss()
                # AP needs the quantiles of the current model
                self.compute_quantiles()
                metrics = evaluate(self.model, self.val_dataloader, self.device)
                self.model.train()
                val_metrics.append(
                    {"epoch": epoch, "iteration": iteration, "loss": val_loss, **metrics}
                )
                tqdm.write(
                    f"epoch {epoch}: val loss {val_loss:.4f}, "
                    f"val AP {metrics['ap']:.3f}, val AUROC {metrics['auroc']:.3f}"
                )
                # rewritten at every validation, so an interrupted run keeps its curves
                pl.DataFrame(train_losses).write_csv(MODELS_DIR / "train_loss.csv")
                pl.DataFrame(val_metrics).write_csv(MODELS_DIR / "val_metrics.csv")

                # the saved model keeps the quantiles computed just above
                if metrics["ap"] > best_ap:
                    best_ap, best_epoch = metrics["ap"], epoch
                    torch.save(self.model.state_dict(), MODEL_PATH)
                elif epoch - best_epoch >= PATIENCE:
                    tqdm.write(f"early stopping: val AP not improved for {PATIENCE} epochs")
                    break

        print(f"best epoch {best_epoch}: val AP {best_ap:.3f}")
        weights = torch.load(MODEL_PATH, map_location=self.device, weights_only=True)
        self.model.load_state_dict(weights)
        print(self.eval())

    def eval(self):
        self.model.eval()
        with torch.inference_mode():
            val = evaluate(self.model, self.eval_dataloader, self.device)
        return val


def main():
    # Fixed seed: same weight init, image order and augmentations at every run.
    # Must come before Trainer(), which creates the student and the autoencoder.
    random.seed(SEED)
    torch.manual_seed(SEED)
    trainer = Trainer()
    trainer.fit()


if __name__ == "__main__":
    main()
