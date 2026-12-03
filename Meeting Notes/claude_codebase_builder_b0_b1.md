# Prompt & Blueprint for Claude: Build the B0 & B1 Baseline Codebase

> **Instructions for the Student:**
> Upload this entire file to Claude (or paste it into your chat prompt) along with your project repository context. This prompt instructs Claude to systematically generate, configure, and verify the complete working codebase for **Baseline B0** (Copy z-band with median color scaling) and **Baseline B1** (Pixelwise linear combination via $1 \times 1$ convolution) for HSC galaxy images at $z = 0.0 - 0.4$.

---

```markdown
# TASK SPECIFICATION FOR CLAUDE: BUILD EXPERIMENT REPOSITORY FOR BASELINES B0 & B1

You are an expert astrophysicist and deep learning research software engineer. Your task is to generate a modular, production-grade PyTorch codebase to build, run, evaluate, and benchmark **Baseline B0** and **Baseline B1** for galaxy band prediction on the **GalaxiesML Hyper Suprime-Cam (HSC)** dataset.

---

## 1. SCIENTIFIC & TECHNICAL CONTEXT

- **Project:** Physics-Informed Missing-Band Prediction (HSC Survey)
- **Target Task:** Predict the HSC $y$-band image ($1 \times 64 \times 64$) from input bands $g, r, i, z$ ($4 \times 64 \times 64$).
- **Sample Selection:** Redshift range $0.0 \le z_{\text{spec}} < 0.4$ with `specz_flag_homogeneous == True`.
- **Dataset Counts:**
  - Training: 84,911 galaxies
  - Validation: 17,146 galaxies
  - Test: 17,072 galaxies
  - Total: 119,129 galaxies
- **Instrument Specs:**
  - Survey: Subaru Hyper Suprime-Cam (HSC)
  - Pixel scale: 0.168 arcsec/pixel
  - Effective wavelengths: $g (4754 \text{ \AA}), r (6175 \text{ \AA}), i (7711 \text{ \AA}), z (8898 \text{ \AA}), y (9762 \text{ \AA})$ [i.e., $g$ (4754 Å), $r$ (6175 Å), $i$ (7711 Å), $z$ (8898 Å), $y$ (9762 Å)]
  - Raw pixel values are sky-subtracted fluxes (negative values are physically valid noise fluctuations).

---

## 2. THE TWO BASELINES TO IMPLEMENT

### Baseline B0: Copy $z$-Band with Median Color Scaling
- **Philosophy:** Non-neural floor test. Is $y$-band simply a scaled copy of $z$-band morphology?
- **Formula:**
  $$\hat{y}(x, y) = z(x, y) \times 10^{-0.4 \times \Delta(z - y)_{\text{median}}}$$
  where $\Delta(z - y)_{\text{median}} = \text{median}(z_{\text{cmodel\_mag}} - y_{\text{cmodel\_mag}})$ computed strictly from valid galaxies in the **training set**.
- **Parameters:** Zero learnable parameters. Fast deterministic execution.

### Baseline B1: Pixelwise Linear Combination ($1 \times 1$ Convolution)
- **Philosophy:** Is $y$-band prediction purely local spectral interpolation across the 4 input bands without spatial/contextual reasoning?
- **Formula:**
  $$\hat{y}(x, y) = w_g \cdot g(x, y) + w_r \cdot r(x, y) + w_i \cdot i(x, y) + w_z \cdot z(x, y) + b$$
- **Architecture:** PyTorch `nn.Conv2d(in_channels=4, out_channels=1, kernel_size=1, bias=True)`.
- **Parameters:** Exactly 5 parameters ($4 \text{ weights} + 1 \text{ bias}$).
- **Optimization:** Trained with L1 loss (`torch.nn.functional.l1_loss`), AdamW optimizer, cosine learning rate scheduler, for 20 epochs.

---

## 3. STRICT ASTRONOMICAL & METHODOLOGICAL RULES

1. **Global Normalization ONLY:**
   - **NEVER** perform per-image min-max scaling ($(\text{img} - \min)/(\max - \min)$). This destroys physical inter-galaxy color and brightness information.
   - Compute global mean ($\mu_b$) and standard deviation ($\sigma_b$) for each band $b \in \{g, r, i, z, y\}$ strictly from the **training set**.
   - Save these statistics to `data/processed/global_stats.json`.
   - Apply standardization: $x_{\text{norm}, b} = (x_b - \mu_b) / (\sigma_b + 10^{-10})$.
   - Provide denormalization utilities for physical photometric measurements.
2. **Astronomically Valid Augmentations Only:**
   - Only allow spatial symmetries: Random 90-degree rotations (`rot90`) and random horizontal/vertical flips.
   - The identical transformation must be applied synchronously across all 5 bands.
   - **NO** color jitter, random crops, Gaussian noise injection, or contrast adjustments.
3. **No Target Leakage:**
   - $y$-band catalog magnitudes (`y_cmodel_mag`) must **NEVER** be fed into the network as input.
4. **Reproducibility:**
   - Seed all random number generators (`torch`, `numpy`, `random`) with explicit seeds: `[42, 123, 2026]`.
5. **Aperture Photometry:**
   - Photometric evaluation must calculate flux within a central circular aperture of radius $r = 15$ pixels (center at coordinate $(32, 32)$ for $64 \times 64$ images).

---

## 4. TARGET CODEBASE REPOSITORY STRUCTURE

Claude, generate the complete, self-contained files corresponding to this layout:

```
band-prediction-b0-b1/
├── config/
│   ├── config.yaml               # Global configuration (paths, seeds, hardware)
│   ├── b0_baseline.yaml          # B0 configuration
│   └── b1_baseline.yaml          # B1 configuration & hyperparameters
├── data/
│   ├── raw/                      # Target directory for Zenodo HDF5 files
│   ├── processed/                # Preprocessed subsets & global_stats.json
│   └── splits/                   # Split verification and ID caches
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── preprocess.py         # Subsetting by redshift & global stats computation
│   │   ├── dataset.py            # HDF5 PyTorch Dataset with lazy loading
│   │   └── augmentation.py       # Coordinated astronomical rotations & flips
│   ├── models/
│   │   ├── __init__.py
│   │   ├── b0_copy_z.py          # B0 baseline predictor class
│   │   └── b1_linear.py          # B1 nn.Module with 1x1 Conv2d
│   ├── training/
│   │   ├── __init__.py
│   │   ├── trainer.py            # Clean training loop with validation & early stopping
│   │   └── logger.py             # CSV / Console / WandB experiment logger
│   └── evaluation/
│       ├── __init__.py
│       ├── metrics.py            # Image metrics: MAE, RMSE, PSNR, SSIM
│       ├── photometry.py         # Aperture flux error, NMAD, mag residual, z-y color error
│       └── evaluator.py          # Unified test-set evaluation pipeline
├── scripts/
│   ├── 01_prepare_data.py        # Filter redshift [0.0, 0.4) and calculate global_stats.json
│   ├── 02_run_b0.py              # Execute B0 baseline on val/test splits
│   ├── 03_train_b1.py            # Train B1 model with seeds [42, 123, 2026]
│   └── 04_benchmark_comparison.py# Compare B0 vs B1, generate tables & markdown report
├── tests/
│   ├── test_data.py              # Sanity checks on shapes, splits, leakage
│   └── test_models.py            # Forward-pass checks for B0 and B1
├── requirements.txt
└── README.md
```

---

## 5. DETAILED FILE-BY-FILE CODE SPECIFICATIONS

### A. Configuration: `config/config.yaml`
```yaml
project:
  name: "hsc_band_prediction_z0_0.4"
  experiment_phase: "baselines_b0_b1"
paths:
  raw_dir: "data/raw"
  processed_dir: "data/processed"
  checkpoints_dir: "results/checkpoints"
  results_dir: "results/metrics"
dataset:
  z_min: 0.0
  z_max: 0.4
  image_size: 64
  bands: ["g", "r", "i", "z", "y"]
  input_bands: ["g", "r", "i", "z"]
  target_band: "y"
  aperture_radius: 15
seeds: [42, 123, 2026]
dataloader:
  batch_size: 64
  num_workers: 4
  pin_memory: true
```

### B. Preprocessing & Stats: `src/data/preprocess.py`
Must provide:
1. `filter_redshift_subset(input_h5, output_h5, z_min=0.0, z_max=0.4)`: Reads HDF5, filters `(specz_redshift >= z_min) & (specz_redshift < z_max) & (specz_flag_homogeneous == True)`, and writes the subset to `output_h5`.
2. `compute_and_save_global_stats(train_h5_path, output_json_path)`: Streams training images in chunks to compute per-band mean and standard deviation without loading the entire 24 GB file into RAM at once.
3. `load_global_stats(stats_json_path)`: Returns the normalization dictionary.

### C. Dataset & Augmentation: `src/data/dataset.py` & `src/data/augmentation.py`
- `GalaxyDataset(h5_path, stats_dict, is_train=False, augment=False)`
  - Lazy HDF5 file handle initialization inside `__getitem__` to avoid multiprocessing deadlocks.
  - Returns dictionary:
    ```python
    {
        'input': torch.Tensor,       # shape: [4, 64, 64] (g, r, i, z standardized)
        'target': torch.Tensor,      # shape: [1, 64, 64] (y standardized)
        'input_raw': torch.Tensor,   # shape: [4, 64, 64] (unnormalized flux for photometry)
        'target_raw': torch.Tensor,  # shape: [1, 64, 64] (unnormalized y-band flux)
        'redshift': torch.Tensor,    # scalar float32
        'object_id': int,            # galaxy ID
        'z_cmodel_mag': float,
        'y_cmodel_mag': float
    }
    ```
- `AstronomicalAugmentation`:
  - Uniform choice of 90, 180, 270 degree rotation.
  - 50% probability horizontal flip, 50% probability vertical flip.
  - Synchronous across all channels.

### D. Models: `src/models/b0_copy_z.py` & `src/models/b1_linear.py`
- **`CopyZBaseline`**:
  - `fit(train_dataset)`: Computes training-set median of `(z_cmodel_mag - y_cmodel_mag)`.
  - Calculates `scale_factor = 10 ** (-0.4 * median_zy_color)`.
  - `predict(input_raw_or_norm)`: Extracts channel index 3 ($z$-band) and multiplies by `scale_factor`.
- **`LinearBaseline`**:
  - Inherits from `nn.Module`.
  - `self.conv = nn.Conv2d(in_channels=4, out_channels=1, kernel_size=1, bias=True)`
  - Forward takes `[B, 4, 64, 64]` and outputs `[B, 1, 64, 64]`.
  - Method `get_weights()`: Returns dictionary with learned coefficients for $g, r, i, z$ and the bias term.

### E. Evaluation Metrics: `src/evaluation/metrics.py` & `src/evaluation/photometry.py`
Must compute:
1. **Pixel Metrics:**
   - MAE ($\text{L1}$)
   - RMSE
   - PSNR (using true data dynamic range or standardized range)
   - SSIM
2. **Photometric Metrics (Center circular aperture $r=15$ pixels):**
   - $\text{Flux}_{\text{pred}} = \sum_{(x-32)^2 + (y-32)^2 \le 15^2} \hat{y}(x, y)$
   - $\text{Flux}_{\text{true}} = \sum_{(x-32)^2 + (y-32)^2 \le 15^2} y_{\text{true}}(x, y)$
   - $\Delta \text{Flux}_{\text{rel}} = (\text{Flux}_{\text{pred}} - \text{Flux}_{\text{true}}) / (\text{Flux}_{\text{true}} + 10^{-10})$
   - Median Relative Flux Error & $\text{NMAD}_{\text{flux}} = 1.4826 \times \text{median}(|\Delta \text{Flux} - \text{median}(\Delta \text{Flux})|)$
   - Predicted magnitude: $m_{\text{pred}} = -2.5 \log_{10}(\max(\text{Flux}_{\text{pred}}, 10^{-30}))$
   - True magnitude: $m_{\text{true}} = -2.5 \log_{10}(\max(\text{Flux}_{\text{true}}, 10^{-30}))$
   - Residual $\Delta m = m_{\text{pred}} - m_{\text{true}}$: Median and $\sigma_{\text{mag}} (\text{NMAD})$
   - Catastrophic Outlier Fraction: $\% \text{ with } |\Delta m| > 0.5 \text{ mag}$
   - Color error $\Delta(z - y) = (z_{\text{flux\_mag}} - y_{\text{pred\_mag}}) - (z_{\text{flux\_mag}} - y_{\text{true\_mag}})$: Median and $\sigma_{\text{color}}$

### F. Execution Scripts
1. `scripts/01_prepare_data.py`:
   - Checks presence of train/val/test raw files.
   - Filters redshift into `data/processed/train_z0_0.4.h5`, etc.
   - Computes and saves `global_stats.json`.
   - Runs verification assertions (e.g. no split ID overlap).
2. `scripts/02_run_b0.py`:
   - Evaluates B0 on validation and test sets.
   - Saves metrics to `results/metrics/b0_test_metrics.json`.
3. `scripts/03_train_b1.py`:
   - Accepts `--seed` argument.
   - Trains for 20 epochs with AdamW (lr=1e-3, weight_decay=1e-5) and L1 loss.
   - Evaluates on test set and logs weights $w_g, w_r, w_i, w_z, b$.
4. `scripts/04_benchmark_comparison.py`:
   - Aggregates results across the 3 seeds for B1.
   - Prints Markdown and LaTeX comparison table between B0 and B1.
   - Produces diagnostic plots:
     * Residual magnitude histogram ($\Delta m$)
     * Predicted vs. True $y$-band flux scatter plot
     * Learned $1 \times 1$ convolution weights bar chart ($w_g, w_r, w_i, w_z$)

---

## 6. WHAT CLAUDE MUST OUTPUT
Claude, generate the complete, self-contained Python source files with docstrings, type annotations, and full error handling so that a student can clone or paste the code and execute immediately without missing imports or placeholder pseudo-code.
```
