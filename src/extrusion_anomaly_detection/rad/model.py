import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import default_collate
from transformers import AutoImageProcessor, AutoModel

from extrusion_anomaly_detection.rad.bank import open_bank
from extrusion_anomaly_detection.rad.scoring import (
    POOL,
    RHO,
    K,
    anomaly_map,
    coreset_similarity,
    image_score,
    neighborhood_similarity,
    retrieve_topk,
)

MODEL_ID = "facebook/dinov3-vitb16-pretrain-lvd1689m"
LAYERS = (10, 12)


def recenter(patches):
    """patches [B, H, W, D] minus the mean patch of each image, l2-normalized."""
    return F.normalize(patches - patches.mean(dim=(1, 2), keepdim=True), dim=-1)


def load_processor(model_id=MODEL_ID):
    # images arrive already resized to 512 by Adam3DDataset: the processor
    # only rescales and normalizes, it does not resize to its default 224
    return AutoImageProcessor.from_pretrained(model_id, do_resize=False)


def collate(batch, processor):
    """DataLoader collate_fn for Adam3DDataset, bound to a processor with
    functools.partial(collate, processor=load_processor()).

    Returns pixel_values float [B, 3, H, W] and the parameters collated as by
    the default collate_fn.
    """
    images, parameters = zip(*batch)
    pixel_values = processor(
        images=torch.stack(images), return_tensors="pt"
    ).pixel_values
    return pixel_values, default_collate(parameters)


class FeatureExtractor(nn.Module):
    """Frozen DINOv3 backbone, loaded on cpu in `dtype` (float16 for cuda)."""

    def __init__(self, model_id=MODEL_ID, layers=LAYERS, dtype=torch.float32):
        super().__init__()
        self.model_id = model_id
        self.layers = tuple(layers)
        self.model = AutoModel.from_pretrained(model_id, dtype=dtype).eval()

        config = self.model.config
        self.patch_size = config.patch_size
        self.hidden_size = config.hidden_size
        # [CLS] + register tokens come before the patch tokens
        self.n_prefix = 1 + getattr(config, "num_register_tokens", 0)

    @torch.inference_mode()
    def extract(self, pixel_values):
        """pixel_values: float [B, 3, H, W], as from collate().

        Returns cls [B, D] l2-normalized and patches {layer: [B, H/p, W/p, D]},
        l2-normalized and recentered (see recenter()).
        """
        b, _, h, w = pixel_values.shape
        grid_h, grid_w = h // self.patch_size, w // self.patch_size

        weight = next(self.model.parameters())
        x = pixel_values.to(weight.device, weight.dtype)

        outputs = self.model(pixel_values=x, output_hidden_states=True)

        # hidden_states[0] is the embedding output, hidden_states[l] is block l
        hidden_states = outputs.hidden_states

        cls = F.normalize(outputs.last_hidden_state[:, 0].float(), dim=-1)

        patches = {}
        for layer in self.layers:
            tokens = hidden_states[layer][:, self.n_prefix :]
            tokens = tokens.reshape(b, grid_h, grid_w, self.hidden_size)
            patches[layer] = recenter(F.normalize(tokens.float(), dim=-1))

        return cls, patches


class RADScorer(nn.Module):
    """Score test images against a bank with `cls` [N, D] and either
    `get_patches` (full MemoryBank) or `get_coreset` (CoresetBank).

    The [CLS] bank and the coreset are buffers, so they follow .to(device);
    the full bank stays on disk and its patches are moved when read.
    """

    def __init__(self, bank, k=K, rho=RHO, pool=POOL):
        super().__init__()
        self.bank = bank
        self.k = k
        self.rho = rho
        self.pool = pool
        self.register_buffer("cls_bank", bank.cls.float())

        self.use_coreset = hasattr(bank, "get_coreset")
        if self.use_coreset:
            for layer in bank.layers:
                vectors, positions = bank.get_coreset(layer)
                self.register_buffer(f"vectors_l{layer}", vectors.float())
                self.register_buffer(f"positions_l{layer}", positions)
        self.n_fallback = 0
        self.n_patches = 0

    @torch.inference_mode()
    def score(self, cls, patches):
        """cls: [D], patches: {layer: [H, W, D]}.

        Returns (score as a 0-dim tensor, amap [512, 512]).
        """
        device = self.cls_bank.device
        idx = retrieve_topk(cls.to(device).float(), self.cls_bank, self.k)

        patch_scores = {}
        for layer, test in patches.items():
            test = test.to(device).float()
            if not self.use_coreset:
                refs = self.bank.get_patches(layer, idx.cpu().numpy())
                sim = neighborhood_similarity(test, refs.to(device).float(), self.rho)
            else:
                vectors = getattr(self, f"vectors_l{layer}")
                positions = getattr(self, f"positions_l{layer}")
                sim, n_missing = coreset_similarity(
                    test, vectors, positions, idx, self.rho
                )
                self.n_fallback += n_missing
                self.n_patches += sim.numel()
            patch_scores[layer] = 1.0 - sim

        amap = anomaly_map(patch_scores)
        return image_score(amap, self.pool), amap


class RADModel(nn.Module):
    """RAD anomaly detector: pixel_values -> anomaly scores, higher = more anomalous.

    coreset=False scores against the full memory bank (~60 ms per image,
    backbone included), coreset=True against the 10% coreset (~40 ms per image).
    bank_dir overrides the default bank path; k, rho and pool default to
    scoring.py. The model is built on cpu; move it with .to(device). On cuda
    pass dtype=torch.float16: the banks were extracted with the backbone in fp16.
    """

    def __init__(
        self,
        coreset=False,
        dtype=torch.float32,
        bank_dir=None,
        k=K,
        rho=RHO,
        pool=POOL,
    ):
        super().__init__()
        bank = open_bank(coreset, bank_dir)
        if not bank.meta.get("recentered"):
            raise ValueError("bank built without recentered patches: rebuild it")
        self.extractor = FeatureExtractor(
            model_id=bank.meta["model_id"], layers=bank.meta["layers"], dtype=dtype
        )
        self.scorer = RADScorer(bank, k=k, rho=rho, pool=pool)

    @torch.inference_mode()
    def forward(self, pixel_values):
        """pixel_values: float [B, 3, H, W], as from collate(). Returns scores [B]."""
        cls, patches = self.extractor.extract(pixel_values)
        return torch.stack(
            [
                self.scorer.score(
                    cls[i], {layer: p[i] for layer, p in patches.items()}
                )[0]
                for i in range(len(pixel_values))
            ]
        )

    def score(self, pixel_values):
        """Same as model(pixel_values); used by evaluation.evaluate()."""
        return self(pixel_values)
