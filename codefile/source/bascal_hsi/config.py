from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List


@dataclass
class BASCALConfig:
    seed: int = 42
    data_dir: Path = Path("data")
    artifact_dir: Path = Path("artifacts")
    datasets: List[str] = field(default_factory=lambda: ["indian_pines", "pavia_university"])

    # Invalid 1-indexed bands to drop for Indian Pines (water absorption bands)
    indian_pines_drop_bands: List[int] = field(
        default_factory=lambda: list(range(104, 109)) + list(range(150, 164)) + [220]
    )

    # Spatial block partitioning (spatially disjoint train / val / cal / test)
    grid_rows: int = 6
    grid_cols: int = 6
    split_ratios: Dict[str, float] = field(
        default_factory=lambda: {"train": 0.45, "val": 0.15, "cal": 0.15, "test": 0.25}
    )

    # SS-CBS
    selected_bands: int = 32
    sscbs_epochs: int = 25
    sscbs_lr: float = 1e-2
    temperature: float = 0.15

    # DSCC + BARL
    num_supertokens: int = 64
    spatial_weight: float = 0.25
    boundary_grad_thresh: float = 0.35

    # Model architecture
    embed_dim: int = 64
    ssm_layers: int = 2
    kan_grid: int = 5
    gat_heads: int = 4
    dropout: float = 0.2
    fusion_alpha: float = 0.5

    # Training & BUF
    epochs: int = 30
    lr: float = 1e-3
    weight_decay: float = 1e-4
    buf_weight: float = 0.2

    # SACP
    alpha_miscoverage: float = 0.10
    spatial_weight_cal: float = 0.4

    # MFBO
    mfbo_trials: int = 8
    fidelities: List[int] = field(default_factory=lambda: [5, 12, 25])

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.artifact_dir.mkdir(parents=True, exist_ok=True)
