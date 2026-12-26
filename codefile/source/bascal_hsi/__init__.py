from .config import BASCALConfig
from .data import load_hsi_dataset, preprocess_and_split
from .models import (
    SSCBSSelector,
    DSCCWithBARL,
    BidirectionalSSM,
    FrequencyAwareKAN,
    MultiScaleGAT,
    BoundaryUncertaintyFusionLayer,
    BoundaryUncertaintyFeedback,
    BASCALHSIModel,
)
from .conformal import SpatiallyAwareConformalPredictor, compute_calibration_metrics
from .metrics import compute_classification_metrics, save_classification_maps
from .optimization import MultiFidelityBayesianOptimizer
