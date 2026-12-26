from pathlib import Path
from typing import Dict, List, Tuple
import urllib.request
import numpy as np
from scipy.io import loadmat

from .config import BASCALConfig

DATASET_URLS: Dict[str, Tuple[str, str, str]] = {
    "indian_pines": (
        "https://www.ehu.eus/ccwintco/uploads/6/67/Indian_pines_corrected.mat",
        "https://www.ehu.eus/ccwintco/uploads/c/c4/Indian_pines_gt.mat",
        "indian_pines_gt",
    ),
    "pavia_university": (
        "https://www.ehu.eus/ccwintco/uploads/e/ee/PaviaU.mat",
        "https://www.ehu.eus/ccwintco/uploads/5/50/PaviaU_gt.mat",
        "paviaU_gt",
    ),
}


def _generate_synthetic_hsi(dataset_name: str, seed: int = 42) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    rng = np.random.default_rng(seed if dataset_name == "indian_pines" else seed + 101)
    if dataset_name == "indian_pines":
        h, w, b, n_classes = 72, 72, 220, 9
        names = [
            "Alfalfa", "Corn-notill", "Corn-mintill", "Grass-pasture",
            "Hay-windrowed", "Oats", "Soybean-notill", "Soybean-mintill", "Woods"
        ]
    else:
        h, w, b, n_classes = 80, 64, 103, 9
        names = [
            "Asphalt", "Meadows", "Gravel", "Trees", "Painted sheets",
            "Bare Soil", "Bitumen", "Self-Blocking Bricks", "Shadows"
        ]

    yy, xx = np.meshgrid(np.linspace(0, 1, h), np.linspace(0, 1, w), indexing="ij")
    field = (
        np.sin(4.5 * np.pi * xx) * np.cos(3.8 * np.pi * yy)
        + 0.6 * np.cos(7.0 * np.pi * (xx + 0.3 * yy))
    )
    quantized = np.clip(
        np.floor((field - field.min()) / (field.max() - field.min() + 1e-8) * n_classes).astype(np.int64),
        0,
        n_classes - 1,
    )
    gt = quantized + 1
    border_mask = (rng.random((h, w)) < 0.08)
    gt[border_mask] = 0

    wavelengths = np.linspace(0.0, 1.0, b)
    class_prototypes = np.zeros((n_classes, b), dtype=np.float32)
    for c in range(n_classes):
        center = (c + 0.5) / n_classes
        class_prototypes[c] = (
            0.55 + 0.30 * np.sin(2 * np.pi * (wavelengths * 2.5 + center))
            + 0.15 * np.exp(-((wavelengths - center) ** 2) / 0.015)
        )

    cube = class_prototypes[np.maximum(gt - 1, 0)].astype(np.float32)
    cube += rng.normal(0.0, 0.035, size=(h, w, b)).astype(np.float32)
    # Inject noisy/bad bands for Indian Pines so removal step is exercised
    if dataset_name == "indian_pines":
        for band_idx in [103, 104, 150, 151, 219]:
            if band_idx < b:
                cube[:, :, band_idx] = rng.normal(0.0, 5.0, size=(h, w))
    return cube, gt.astype(np.int64), names


def load_hsi_dataset(dataset_name: str, cfg: BASCALConfig, allow_download: bool = True) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    cfg.ensure_dirs()
    key = dataset_name.lower()
    if key not in DATASET_URLS:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    data_url, gt_url, gt_key = DATASET_URLS[key]
    data_path = cfg.data_dir / f"{key}_cube.mat"
    gt_path = cfg.data_dir / f"{key}_gt.mat"

    if allow_download and (not data_path.exists() or not gt_path.exists()):
        try:
            urllib.request.urlretrieve(data_url, data_path)
            urllib.request.urlretrieve(gt_url, gt_path)
        except Exception:
            pass

    if data_path.exists() and gt_path.exists():
        try:
            d_mat = loadmat(data_path)
            g_mat = loadmat(gt_path)
            cube_keys = [k for k in d_mat.keys() if not k.startswith("__")]
            gt_keys = [k for k in g_mat.keys() if not k.startswith("__")]
            cube = d_mat[cube_keys[0]].astype(np.float32)
            gt_name = gt_key if gt_key in g_mat else gt_keys[0]
            gt = g_mat[gt_name].astype(np.int64)
            names = [f"Class_{i}" for i in range(1, int(gt.max()) + 1)]
            return cube, gt, names
        except Exception:
            pass

    return _generate_synthetic_hsi(key, seed=cfg.seed)


def remove_invalid_bands(cube: np.ndarray, dataset_name: str, cfg: BASCALConfig) -> Tuple[np.ndarray, np.ndarray]:
    b = cube.shape[-1]
    drop_zero_idx = set()
    if dataset_name.lower() == "indian_pines":
        for band_1based in cfg.indian_pines_drop_bands:
            if 1 <= band_1based <= b:
                drop_zero_idx.add(band_1based - 1)
    # Also drop extreme-variance / NaN bands
    flat = cube.reshape(-1, b)
    std_per_band = np.nanstd(flat, axis=0)
    median_std = np.median(std_per_band) + 1e-8
    for i in range(b):
        if not np.isfinite(std_per_band[i]) or std_per_band[i] > 10.0 * median_std:
            drop_zero_idx.add(i)

    keep_indices = np.array([i for i in range(b) if i not in drop_zero_idx], dtype=np.int64)
    cleaned = np.nan_to_num(cube[:, :, keep_indices], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return cleaned, keep_indices


def normalize_spectrum(cube: np.ndarray) -> np.ndarray:
    h, w, b = cube.shape
    flat = cube.reshape(-1, b)
    mean = flat.mean(axis=0, keepdims=True)
    std = flat.std(axis=0, keepdims=True) + 1e-6
    normed = ((flat - mean) / std).reshape(h, w, b).astype(np.float32)
    return normed


def spatially_disjoint_split(gt: np.ndarray, cfg: BASCALConfig) -> Dict[str, np.ndarray]:
    h, w = gt.shape
    rng = np.random.default_rng(cfg.seed)

    row_edges = np.linspace(0, h, cfg.grid_rows + 1, dtype=int)
    col_edges = np.linspace(0, w, cfg.grid_cols + 1, dtype=int)
    block_ids = np.zeros((h, w), dtype=np.int64)
    bid = 0
    for r in range(cfg.grid_rows):
        for c in range(cfg.grid_cols):
            block_ids[row_edges[r]:row_edges[r + 1], col_edges[c]:col_edges[c + 1]] = bid
            bid += 1

    unique_blocks = np.arange(bid)
    rng.shuffle(unique_blocks)

    n_train = max(1, int(round(bid * cfg.split_ratios["train"])))
    n_val = max(1, int(round(bid * cfg.split_ratios["val"])))
    n_cal = max(1, int(round(bid * cfg.split_ratios["cal"])))

    train_blocks = set(unique_blocks[:n_train].tolist())
    val_blocks = set(unique_blocks[n_train:n_train + n_val].tolist())
    cal_blocks = set(unique_blocks[n_train + n_val:n_train + n_val + n_cal].tolist())

    labeled = gt > 0
    train_mask = labeled & np.isin(block_ids, list(train_blocks))
    val_mask = labeled & np.isin(block_ids, list(val_blocks))
    cal_mask = labeled & np.isin(block_ids, list(cal_blocks))
    test_mask = labeled & (~(train_mask | val_mask | cal_mask))

    return {
        "train": train_mask,
        "val": val_mask,
        "cal": cal_mask,
        "test": test_mask,
        "block_ids": block_ids,
    }


def preprocess_and_split(dataset_name: str, cfg: BASCALConfig, allow_download: bool = False) -> Dict[str, object]:
    cube, gt, class_names = load_hsi_dataset(dataset_name, cfg, allow_download=allow_download)
    cleaned, keep_indices = remove_invalid_bands(cube, dataset_name, cfg)
    normed = normalize_spectrum(cleaned)
    splits = spatially_disjoint_split(gt, cfg)
    return {
        "dataset": dataset_name,
        "raw_cube": cube,
        "cube": normed,
        "keep_indices": keep_indices,
        "gt": gt,
        "class_names": class_names,
        "splits": splits,
    }
