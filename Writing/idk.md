
# Software Requirements Specification (SRS) Outline
## Physics-Informed Galaxy Band Prediction — Baselines B0 & B1

---

### 1. Purpose (Business Requirements)

- **Scientific Objective:** Establish rigorous empirical baselines (B0 & B1) for predicting the missing HSC \(y\)-band (9762 Å) from \(g, r, i, z\) broadband images at redshift \(z = 0.0 - 0.4\).
- **Business/Research Need:** Modern wide-field surveys (Rubin LSST, Euclid, Roman, HSC) frequently have missing, shallow, or corrupted bands. A validated band-synthesis pipeline enables data recovery and anomaly discovery.
- **Core Question:** Does embedding astrophysical SED physics outperform standard data-driven deep learning? This phase provides the lower-bound benchmarks required before any neural modeling.
- **Deliverable:** A reproducible B0/B1 benchmark report with quantitative photometric metrics, presented to the research group.
- **Success Criteria:** Validated data pipeline, 3-seed B1 statistics, and a completed benchmark comparison table (Slide 10 format) with zero test-set contamination during tuning.

---

### 2. Scope (In-scope / Out of Scope)

**In-Scope:**
- Data acquisition, filtering (\(0.0 \leq z_{\text{spec}} < 0.4\)), and caching from GalaxiesML (Subaru HSC).
- Global per-band standardization statistics computation (training set only).
- Baseline **B0**: Copy-\(z\) with median color scaling (zero parameters).
- Baseline **B1**: Pixelwise \(1\times1\) linear regression (5 learnable parameters, L1 loss, AdamW, 20 epochs, 3 seeds).
- Evaluation metrics: aperture flux error, NMAD, magnitude residuals, catastrophic outlier fraction, \((z-y)\) color fidelity.
- Benchmark comparison report generation.

**Out-of-Scope (Future Phases):**
- Phase 2 deep learning baselines (**B2** Compact U-Net, **B3** U-Net + Redshift FiLM + Heteroscedastic NLL).
- Phase 3 physics-informed differentiable renderers (**P1–P3**) and sanity control (**C1**).
- Scientific anomaly discovery pipeline (post-calibration).
- Real-time inference or production deployment.

---

### 3. Functional Requirements

#### 3.1 Features

| ID | Feature | Description |
|----|---------|-------------|
| FR-01 | Data Audit & Caching | `01_prepare_data.py`: download raw HDF5 from Zenodo, filter secure spectroscopic redshifts, produce train/val/test splits (84,911 / 17,146 / 17,072), cache `global_stats.json`. |
| FR-02 | Split Integrity Verification | Enforce `len(train_ids ∩ test_ids) == 0`; test set locked until final evaluation. |
| FR-03 | Baseline B0 Execution | `02_run_b0.py`: fit \(\Delta(z-y)_{\text{median}}\) on training catalog; compute scale \(= 10^{-0.4 \Delta(z-y)}\); predict \(\hat{y} = z \times \text{scale}\). |
| FR-04 | Baseline B1 Training | `03_train_b1.py`: \(1\times1\) 2D convolution over 4 input channels + bias; L1 loss; AdamW (lr \(10^{-3}\), wd \(10^{-5}\)); 20 epochs; seeds [42, 123, 2026]. |
| FR-05 | Learned Weight Logging | Record \(w_g, w_r, w_i, w_z, b\) per seed; verify expected ordering \(w_z > w_i > w_r > w_g\). |
| FR-06 | Evaluation Suite | Aperture flux (\(r=15\) px), NMAD\(_{\text{flux}}\), magnitude residuals, \(\sigma_{\text{mag}}\) (NMAD), outlier % (\(|\Delta m| > 0.5\)), \(\Delta(z-y)\) color error. |
| FR-07 | Comparison Report | `04_benchmark_comparison.py`: generate B0 vs. B1 table (mean ± std across seeds) with PSNR/SSIM as secondary metrics. |
| FR-08 | Denormalization Correctness | All predictions and metrics computed in physical flux units via inverse global standardization. |

#### 3.2 Data Handling Logic

- **Input dimensions:** \(5 \times 64 \times 64\) (channels \(g, r, i, z, y\)); pixel scale 0.168 arcsec/pixel.
- **Values:** Calibrated sky-subtracted linear flux densities; **negative flux pixels preserved** (valid noise).
- **Normalization (mandatory):** Global per-band standardization only — \(x_{\text{norm},b} = (x_b - \mu_b)/\sigma_b\), with \(\mu_b, \sigma_b\) computed across the entire training set. **Per-image min-max scaling is strictly forbidden** (destroys inter-galaxy colors and absolute fluxes).
- **Augmentations (permitted only):** Random \(90^\circ/180^\circ/270^\circ\) rotations, horizontal/vertical flips — applied identically across all 5 bands.
- **Augmentations (forbidden):** Color jitter, random cropping, affine shears, noise injection.
- **Target:** \(y\)-band (9762 Å); input channels \(g, r, i, z\).

#### 3.3 Regulator and Compliance Needs

- **Data licensing:** Compliance with Subaru HSC / GalaxiesML benchmark repository terms of use and Zenodo citation requirements.
- **Reproducibility:** Fixed random seeds [42, 123, 2026]; versioned scripts; deterministic data splits.
- **Research integrity:** Test set must remain untouched during hyperparameter tuning and model selection (no data leakage).
- **Documentation:** All metrics, weights, and configuration files archived for peer review.

---

### 4. Non-Functional Requirements

#### 4.1 Security

- Read-only access to raw HDF5 archives; cached statistics and checkpoints written to isolated project directories.
- No external network calls during training except the initial Zenodo download.
- Integrity verification (checksums) of downloaded data files.

#### 4.2 Reliability

- No memory leaks during B0/B1 execution (explicit Decision Gate G1 check).
- Deterministic, reproducible training across the 3 seeds.
- Graceful failure handling for missing/corrupt HDF5 files or malformed redshift flags.
- Atomic writes for `global_stats.json` and checkpoints to prevent partial-state corruption.

#### 4.3 Compatibility

- Python 3.x with PyTorch (torch.nn.functional.l1_loss), NumPy, h5py, Astropy.
- Cross-platform execution (Linux/macOS); CPU-sufficient for B0/B1 (GPU optional).
- Output tables compatible with Marp markdown → PDF export workflow.

#### 4.4 Maintainability

- Modular script structure (`01_prepare_data.py` → `04_benchmark_comparison.py`) with single responsibility per script.
- Centralized configuration for hyperparameters (lr, weight decay, epochs, seeds, aperture radius).
- Clear function-level docstrings; unit tests for standardization/denormalization round-trips.
- Repository skeleton built and verified via the `claude_codebase_builder_b0_b1.md` guideline.

#### 4.5 Usability

- Single-command execution per pipeline stage.
- Human-readable console logging of counts, weights, and metrics.
- Benchmark table auto-populated in the exact Slide 10 structure (Params, MAE, PSNR, SSIM, Flux NMAD, σ(mag), Outlier %, σ(z−y)).
- Student discussion prompts auto-included in the final report.

---

### 5. Interface Requirements

| Interface | Type | Description |
|-----------|------|-------------|
| Data Input | HDF5 (Zenodo) | Raw Subaru HSC cutouts + spectroscopic catalog |
| Stats Cache | JSON | `global_stats.json` (per-band μ, σ) |
| Training Scripts | CLI (Python) | `01_prepare_data.py`, `02_run_b0.py`, `03_train_b1.py` |
| Report Generator | CLI (Python) | `04_benchmark_comparison.py` |
| Presentation | Marp Markdown → PDF | `b0_b1_experiment_presentation.md` |
| Model Output | NumPy arrays / FITS-like maps | Predicted \(y\)-band \(64\times64\) flux maps |
| Metrics Output | CSV / Markdown table | Per-seed and aggregated statistics |

---

### 6. Performance Requirements

#### 6.1 Response Time

- Data audit & caching: completes within a single session on standard workstation hardware.
- B0 inference: near-instantaneous (zero-parameter transform) over the full test set.
- B1 training: 20 epochs × 3 seeds within practical research iteration time on CPU/GPU.

#### 6.2 Throughput / Capacity

- Handle full dataset: 119,129 galaxies total (84,911 train / 17,146 val / 17,072 test).
- Batch processing of \(5\times64\times64\) tensors without memory overflow.
- Support repeated 3-seed runs without state carryover.

#### 6.3 Scalability

- Pipeline must extend cleanly to Phase 2 (B2 ~2M-param U-Net, B3 FiLM + heteroscedastic NLL) and Phase 3 (P1–P3 differentiable renderers, C1 control).
- Data loader and metric modules designed for channel-count and image-size generality (future bands/resolutions).
- Checkpointing and logging scalable to larger deep models without refactoring evaluation code.

---

### 7. Appendices and Glossary

**Appendix A — Benchmark Table Template (Slide 10)**

| Model | Params | Test MAE ↓ | PSNR (dB) ↑ | SSIM ↑ | Flux NMAD ↓ | σ (mag) ↓ | Outlier % ↓ | σ (z−y) ↓ |
|-------|--------|-----------|-------------|--------|-------------|-----------|-------------|-----------|
| B0 (Copy-z) | 0 | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| B1 (Linear 1×1) | 5 | TBD | TBD | TBD | TBD | TBD | TBD | TBD |

**Appendix B — Decision Gate G1 Checklist**
- ☐ B0 and B1 executed and validated without memory leaks
- ☐ Global statistics saved and correctly denormalizing
- ☐ Aperture photometry routines match catalog magnitudes
- ☐ 3-seed evaluation statistics logged

**Appendix C — Roadmap Reference**
B0 → B1 → B2 (Compact U-Net) → B3 (U-Net + FiLM + NLL) → P1–P3 (Physics-Informed Renderers) → C1 (Sanity Control)

**Glossary**

| Term | Definition |
|------|------------|
| **HSC** | Hyper Suprime-Cam (Subaru Telescope wide-field imager) |
| **SED** | Spectral Energy Distribution |
| **NMAD** | Normalized Median Absolute Deviation (\(1.4826 \times \text{median}(\|x - \text{median}(x)\|)\)) |
| **FiLM** | Feature-wise Linear Modulation |
| **NLL** | Negative Log-Likelihood |
| **DSPS / FSPS** | Diffstar / Flexible Stellar Population Synthesis |
| **AGN** | Active Galactic Nucleus |
| **\(z_{\text{spec}}\)** | Spectroscopic redshift |
| **Aperture Flux** | Sum of flux within central circular aperture (\(r=15\) px) |
| **Catastrophic Outlier** | Galaxy with \(\|\Delta m\| > 0.5\) mag |

---

*This SRS outline follows the RSS Document Template structure and covers Phase 1 (B0 & B1) of the Physics-Informed Galaxy Band Prediction project, with explicit provisions for future phases B2, B3, P1–P3, and C1.*


