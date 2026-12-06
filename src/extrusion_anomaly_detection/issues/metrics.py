import numpy as np
import torch
from sklearn.metrics import average_precision_score
from tqdm import tqdm


def collect_scores(model, dataloader, device):
    scores, labels, defects, objects = [], [], [], []

    model.eval()
    with torch.inference_mode():
        for image, parameters in tqdm(dataloader):
            image = image.to(device)
            scores.append(model.score(image).reshape(-1).cpu())
            labels.append(parameters["label"])
            defects += parameters["defect"]
            objects += parameters["object"]

    return (
        torch.cat(scores).numpy(),
        torch.cat(labels).numpy(),
        np.array(defects),
        np.array(objects),
    )


def ap_at_prevalence(labels, scores, prevalence=0.1, n_draws=1000, seed=0):
    rng = np.random.default_rng(seed)
    normal = np.flatnonzero(labels == 0)
    anomalous = np.flatnonzero(labels == 1)
    n_anomalous = round(len(normal) * prevalence / (1 - prevalence))

    aps = []
    for _ in range(n_draws):
        drawn = rng.choice(anomalous, n_anomalous, replace=False)
        subset = np.concatenate([normal, drawn])
        aps.append(average_precision_score(labels[subset], scores[subset]))
    return float(np.mean(aps)), float(np.std(aps))
