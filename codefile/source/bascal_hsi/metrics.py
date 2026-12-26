from pathlib import Path
from typing import Dict, List
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score


def compute_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> Dict[str, object]:
    oa = float(accuracy_score(y_true, y_pred))
    per_class_f1 = f1_score(y_true, y_pred, labels=list(range(num_classes)), average=None, zero_division=0)
    macro_f1 = float(np.mean(per_class_f1))
    kappa = float(cohen_kappa_score(y_true, y_pred))

    class_accs = []
    for c in range(num_classes):
        mask = y_true == c
        class_accs.append(float((y_pred[mask] == c).mean()) if np.any(mask) else 0.0)
    aa = float(np.mean(class_accs))

    return {
        "oa": oa,
        "aa": aa,
        "macro_f1": macro_f1,
        "kappa": kappa,
        "class_accs": class_accs,
    }


def save_classification_maps(
    out_dir: Path,
    dataset_name: str,
    gt: np.ndarray,
    pred_map: np.ndarray,
    uncertainty_map: np.ndarray,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    axes[0].imshow(gt, cmap="tab20")
    axes[0].set_title(f"{dataset_name} Ground Truth")
    axes[1].imshow(pred_map, cmap="tab20")
    axes[1].set_title("BASCAL-HSI Prediction")
    im = axes[2].imshow(uncertainty_map, cmap="inferno")
    axes[2].set_title("Boundary / Uncertainty Map")
    plt.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    plt.tight_layout()
    save_path = out_dir / f"{dataset_name}_maps.png"
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path
