from typing import Dict, Tuple
import numpy as np
import torch
import torch.nn.functional as F


def compute_calibration_metrics(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> Dict[str, float]:
    # probs: (N, C), labels: (N,) 0-indexed
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    accuracies = (predictions == labels).astype(np.float64)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(labels)
    for i in range(n_bins):
        mask = (confidences > bins[i]) & (confidences <= bins[i + 1])
        if np.any(mask):
            ece += (mask.sum() / n) * abs(accuracies[mask].mean() - confidences[mask].mean())

    one_hot = np.eye(probs.shape[1])[labels]
    brier = float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))
    clipped = np.clip(probs, 1e-12, 1.0)
    nll = float(-np.mean(np.log(clipped[np.arange(n), labels])))
    return {"ece": float(ece), "brier": brier, "nll": nll}


class SpatiallyAwareConformalPredictor:
    '''SACP: Conformal prediction with spatial boundary weighting.'''

    def __init__(self, alpha: float = 0.10, spatial_weight: float = 0.4):
        self.alpha = alpha
        self.spatial_weight = spatial_weight
        self.q_hat: float = 0.5

    def calibrate(self, probs: np.ndarray, labels: np.ndarray, boundary_risk: np.ndarray) -> float:
        # probs: (M, C), labels: (M,) 0-indexed, boundary_risk: (M,)
        true_probs = probs[np.arange(len(labels)), labels]
        scores = 1.0 - true_probs
        weighted_scores = scores * (1.0 + self.spatial_weight * np.clip(boundary_risk, 0.0, 1.0))
        n = len(weighted_scores)
        level = min(1.0, np.ceil((n + 1) * (1.0 - self.alpha)) / max(n, 1))
        self.q_hat = float(np.quantile(weighted_scores, level))
        return self.q_hat

    def predict_sets(self, probs: np.ndarray, boundary_risk: np.ndarray) -> Tuple[np.ndarray, Dict[str, float]]:
        thresholds = self.q_hat / (1.0 + self.spatial_weight * np.clip(boundary_risk[:, None], 0.0, 1.0))
        pred_sets = (1.0 - probs) <= thresholds
        # Guarantee non-empty set
        empty = pred_sets.sum(axis=1) == 0
        if np.any(empty):
            pred_sets[empty, probs[empty].argmax(axis=1)] = True
        avg_set_size = float(pred_sets.sum(axis=1).mean())
        return pred_sets, {"q_hat": self.q_hat, "avg_set_size": avg_set_size}

    @staticmethod
    def evaluate_coverage(pred_sets: np.ndarray, labels: np.ndarray) -> float:
        covered = pred_sets[np.arange(len(labels)), labels]
        return float(np.mean(covered))
