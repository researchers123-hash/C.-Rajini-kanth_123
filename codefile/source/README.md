# Hyperspectral Image Classification Through Adaptive Spectral-Spatial Feature Extraction and Deep Representation Learning for Enhanced Accuracy and Generalization

End-to-end modular PyTorch implementation of the **BASCAL-HSI** framework for hyperspectral image (HSI) classification on **Indian Pines** and **Pavia University** (with automatic deterministic synthetic HSI fallback when offline/unfetched so every notebook runs end-to-end without mock stubs).

## Repository Structure (`source/`)

- `requirements.txt` — Python dependencies.
- `README.md` — Project documentation and execution guide.
- `bascal_hsi/` — Real, reusable Python modules imported by all notebooks:
  - `config.py` — Dataset specifications, spatially disjoint split config, hyperparameters, and artifact paths.
  - `data.py` — Dataset loader (real `.mat` download/cache + deterministic fallback), invalid-band removal, spectral normalization, and spatially disjoint block partitioning (train / val / calibration / test).
  - `models.py` — Real PyTorch implementations of:
    - **SS-CBS** (Spectral–Spatial Contrastive Band Selection)
    - **DSCC + BARL** (Dual-stage Spectrum-Constrained Clustering + Boundary-Adaptive Refinement Layer)
    - **Bi-SSM** (Bidirectional Selective State-Space Network)
    - **FA-KAN** (Frequency-Aware Kolmogorov–Arnold Network with FFT decomposition & B-spline/RBF basis functions)
    - **MS-GAT** (Multi-Scale Graph Attention Network)
    - **BUFL** (Boundary- and Uncertainty-Aware Fusion Layer)
    - **BUF** (Boundary–Uncertainty Feedback mechanism)
    - **BASCALHSIModel** (Full integrated network)
  - `conformal.py` — **SACP** (Spatially Aware Conformal Prediction) & calibration metrics (ECE, Brier score, NLL, empirical coverage, prediction-set size).
  - `metrics.py` — OA, AA, Macro-F1, Cohen's kappa, class-wise accuracy, classification map & uncertainty map visualization.
  - `optimization.py` — **MFBO** (Multi-Fidelity Bayesian Optimization using Gaussian Process / Surrogate + Successive Halving).
- `notebooks/` — Step-by-step Jupyter notebooks:
  - `01_data_acquisition.ipynb` — Step 1: Hyperspectral Data Acquisition
  - `02_preprocessing.ipynb` — Step 2: Invalid-Band Removal, Normalization & Spatially Disjoint Partitioning
  - `03_band_selection_sscbs.ipynb` — Step 3: Spectral–Spatial Contrastive Band Selection (SS-CBS)
  - `04_1_dscc_barl.ipynb` — Step 4.1: DSCC with Boundary-Adaptive Refinement Layer (BARL)
  - `04_2_bi_ssm.ipynb` — Step 4.2: Bidirectional Selective State-Space Network (Bi-SSM)
  - `04_3_fa_kan.ipynb` — Step 4.3: Frequency-Aware Kolmogorov–Arnold Network (FA-KAN)
  - `04_4_ms_gat.ipynb` — Step 4.4: Multi-Scale Graph Attention Network (MS-GAT)
  - `04_5_bufl_fusion.ipynb` — Step 4.5: Boundary- and Uncertainty-Aware Fusion Layer (BUFL)
  - `04_6_buf_feedback.ipynb` — Step 4.6: Boundary–Uncertainty Feedback (BUF) Mechanism
  - `04_7_sacp_conformal.ipynb` — Step 4.7: Spatially Aware Conformal Prediction (SACP)
  - `04_8_mfbo_optimization.ipynb` — Step 4.8: Multi-Fidelity Bayesian Optimization (MFBO)
  - `04_9_evaluation_and_maps.ipynb` — Step 4.9: Final Classification, Calibration & Spatial Uncertainty Maps
- `main.ipynb` — Master orchestration notebook that executes all step notebooks sequentially via `nbformat`/Python kernel or imports `bascal_hsi` modules directly and prints a consolidated summary table.

## Quick Start

```bash
cd source
pip install -r requirements.txt
jupyter lab main.ipynb
```

Or run headless:

```bash
cd source
jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb main.ipynb
```
