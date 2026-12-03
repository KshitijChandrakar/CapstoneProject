---
marp: true
theme: default
paginate: true
header: "Physics-Informed Galaxy Band Prediction | Models B2, B3, P1 & P2"
footer: "Subaru HSC Survey (z = 0.0–0.4) | Research Execution Guidelines"
backgroundColor: #0d1117
color: #c9d1d9
style: |
    section {
      font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
      padding: 38px 50px;
      background-color: #0d1117;
      color: #c9d1d9;
      font-size: 21px;
    }
    h1 {
      color: #58a6ff;
      font-size: 36px;
      margin-bottom: 8px;
    }
    h2 {
      color: #79c0ff;
      font-size: 27px;
      border-bottom: 1px solid #30363d;
      padding-bottom: 6px;
      margin-top: 0;
    }
    h3 {
      color: #f0883e;
      font-size: 22px;
    }
    p, li {
      line-height: 1.45;
    }
    code {
      background-color: #161b22;
      color: #7ee787;
      padding: 2px 6px;
      border-radius: 4px;
      font-size: 18px;
    }
    pre {
      background-color: #161b22;
      border: 1px solid #30363d;
      border-radius: 6px;
      padding: 10px 14px;
      font-size: 16px;
    }
    table {
      border-collapse: collapse;
      width: 100%;
      margin-top: 10px;
      font-size: 17px;
    }
    th {
      background-color: #21262d;
      color: #58a6ff;
      border: 1px solid #30363d;
      padding: 6px 10px;
    }
    td {
      border: 1px solid #30363d;
      padding: 5px 10px;
      background-color: #161b22;
    }
    .highlight-box {
      background: #161b22;
      border-left: 4px solid #58a6ff;
      padding: 10px 16px;
      border-radius: 0 6px 6px 0;
      margin: 10px 0;
    }
    .warning-box {
      background: #241416;
      border-left: 4px solid #f85149;
      padding: 10px 16px;
      border-radius: 0 6px 6px 0;
      margin: 10px 0;
    }
    .success-box {
      background: #0f241a;
      border-left: 4px solid #3fb950;
      padding: 10px 16px;
      border-radius: 0 6px 6px 0;
      margin: 10px 0;
    }
    footer {
      font-size: 13px;
      color: #8b949e;
    }
    header {
      font-size: 13px;
      color: #8b949e;
    }
---

<!-- _class: lead -->

# Physics-Informed Galaxy Band Prediction

## Phase 2 & 3: Deep Baselines (B2, B3) & Physics Renderers (P1, P2)

### Theory, Model Nuances, Curriculum Training & Benchmarking

**Dataset:** Subaru Hyper Suprime-Cam (HSC) `grizy` Images  
**Regime:** Redshift $0.0 \le z_{\text{spec}} < 0.4$ (119,129 galaxies)  
**Task:** Predict $y$-band (9762 Å) from $g, r, i, z$  
**Date:** October 2026

---

## 1. The Experimental Progression: Why These 4 Models?

```
┌─────────────────────────────────────────────────────────────────────────┐
│ Previous Milestone: B0 (Median Copy-z) & B1 (Pixelwise Linear 1x1 Conv) │
└────────────────────────────────────┬────────────────────────────────────┘
                                     │
                                     ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ Baseline B2: Compact U-Net (~2M params)                                 │
│ ➔ Does adding spatial convolutional context beat pixelwise linear?      │
└────────────────────────────────────┬────────────────────────────────────┘
                                     │
                                     ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ Baseline B3: U-Net + Redshift FiLM + Heteroscedastic Aleatoric Loss     │
│ ➔ THE CRITICAL CONTROL: Capacity-matched, z-aware, uncertainty-aware.   │
└────────────────────────────────────┬────────────────────────────────────┘
                                     │
                                     ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ Physics P1: U-Net Encoder + Learned SED Basis & Differentiable Renderer │
│ ➔ Does factorizing into shared spectral maps & filter curves help?     │
└────────────────────────────────────┬────────────────────────────────────┘
                                     │
                                     ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ Physics P2: U-Net Encoder + Physical SPS Basis (DSPS/FSPS)              │
│ ➔ Does forcing the latent space onto real astrophysics boost accuracy?  │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Model 1 — Baseline B2: Compact U-Net

### Hypothesis & Motivation:

Galaxies have spatially varying features: bulges, disks, spiral arms, and starburst clumps. Pure pixelwise mapping (B1) ignores spatial context. Can a standard convolutional encoder-decoder solve this?

### Architecture Nuances (~2M parameters):

- **Input:** $x \in \mathbb{R}^{B \times 4 \times 64 \times 64}$ ($g, r, i, z$ normalized) $\rightarrow$ **Output:** $\hat{y} \in \mathbb{R}^{B \times 1 \times 64 \times 64}$.
- **Encoder:** 4 downsampling stages with double $3 \times 3$ convolutions, BatchNorm, and LeakyReLU(0.2). Channels: $32 \rightarrow 64 \rightarrow 128 \rightarrow 256$.
- **Bottleneck:** 512 channels at spatial resolution $4 \times 4$.
- **Decoder:** 4 transposed convolution stages with skip connections ($512 \rightarrow 256 \rightarrow 128 \rightarrow 64 \rightarrow 32$) followed by $1 \times 1$ convolution to 1 channel.
- **Loss:** $\mathcal{L}_{\text{B2}} = \text{L1}(\hat{y}, y) = \frac{1}{HW} \sum_{x,y} |\hat{y}(x,y) - y(x,y)|$.
- **Optimization:** AdamW ($\text{lr} = 2 \times 10^{-4}$, weight decay $= 10^{-5}$), batch size 32, cosine scheduler.

---

## 3. Model 2 — Baseline B3: The Critical Control

<div class="warning-box">
<b>Why B3 is Essential:</b> Many machine learning papers claim a physics model works because it beats B0 or B2. That is scientifically invalid! The physics model uses redshift $z$ and predicts multiple bands. <b>B3 gives the baseline network identical redshift information and loss capacity.</b> If physics cannot beat B3, the physics adds zero value!
</div>

### Two Major Enhancements over B2:

1. **Redshift Conditioning via FiLM (Feature-wise Linear Modulation):**
    - Galaxy spectral breaks shift with $(1 + z)$. The network needs to know $z_{\text{spec}}$.
    - Redshift $z$ is injected into the bottleneck features using affine modulation.
2. **Heteroscedastic Aleatoric Uncertainty Output:**
    - Instead of 1 channel, B3 outputs **2 channels**:
        - Channel 0: Predicted mean flux $\mu(x, y)$
        - Channel 1: Predicted log-variance $s(x, y) = \log(\sigma^2(x, y))$
    - Captures per-pixel observation noise (sky background noise, Poisson shot noise).

---

## 4. B3 Architecture: FiLM & Heteroscedastic NLL Loss

### FiLM Formulation at Bottleneck:

Given scalar $z_{\text{spec}} \in [0.0, 0.4)$ and bottleneck feature map $\mathbf{F} \in \mathbb{R}^{B \times 512 \times 4 \times 4}$:
$$\gamma(z) = \mathbf{W}_\gamma z + \mathbf{b}_\gamma \in \mathbb{R}^{B \times 512 \times 1 \times 1}, \quad \beta(z) = \mathbf{W}_\beta z + \mathbf{b}_\beta \in \mathbb{R}^{B \times 512 \times 1 \times 1}$$
$$\mathbf{F}_{\text{conditioned}} = \gamma(z) \odot \mathbf{F} + \beta(z)$$

### Gaussian Negative Log-Likelihood (NLL) Loss:

$$\mathcal{L}_{\text{NLL}} = \frac{1}{2} \sum_{x, y} \left[ s(x, y) + \frac{(y(x, y) - \mu(x, y))^2}{\exp(s(x, y)) + \epsilon} \right]$$

- When pixel residual $|y - \mu|$ is large, the network can increase $s$ to mitigate the penalty, but is constrained by the $\log(\sigma^2)$ regularization penalty!
- **Uncertainty Calibration Metric:** Check if $68\%$ of true pixel values fall within $\mu \pm 1\sigma$ and $95\%$ within $\mu \pm 2\sigma$.

---

## 5. Model 3 — Physics Model P1: Differentiable Renderer

### The Core Physical Philosophy:

Instead of treating pixels as independent colors, every pixel in a galaxy consists of stars emitting light across continuous wavelength $\lambda$. Light passes through Subaru HSC filter transmission curves $T_b(\lambda)$ to form images.

```
[Input g, r, i, z] ──► [U-Net Encoder] ──► [Latent SED Maps a_k(x, y) ≥ 0]  (K=8 maps)
                                                    │
      [HSC Transmission Curves T_b(λ)] ─────┐       ▼
      [Learned Spectral Basis S_k(λ)] ──────┼─► [Differentiable Renderer]
      [Redshift z_spec] ────────────────────┘       │
                                                    ├──► Predicted Target: y-band
                                                    └──► Self-Reconstruction: g, r, i, z
```

### Key Nuances:

1. **Non-Negativity:** Starlight is strictly non-negative. $a_k(x, y) = \text{softplus}(\text{Decoder}(x)) \ge 0$.
2. **Shared Latent Spectral Space:** The same $K$ coefficient maps must explain all 5 bands simultaneously!

---

## 6. P1 Mathematical Formulation & Redshift Grid

### The Filter Response Matrix $R[b, k, z]$:

- Shape: $[5 \text{ bands}, K \text{ basis components}, N_z \text{ redshift points}]$ (where $K=8, N_z=20$).
- For P1, $R$ is **learnable**: `self.R = nn.Parameter(torch.randn(5, K, 20).abs() * 0.1)`.

### Continuous Redshift Linear Interpolation:

For galaxy $i$ with continuous redshift $z_i \in [0.0, 0.4)$:
$$z_{\text{norm}} = \frac{z_i - 0.0}{0.4 - 0.0} \times (N_z - 1), \quad j = \lfloor z_{\text{norm}} \rfloor, \quad f = z_{\text{norm}} - j$$
$$R_{\text{interp}}[b, k, z_i] = (1 - f) \cdot R[b, k, j] + f \cdot R[b, k, j+1]$$

### Forward Rendering Equation (Batch Matrix Multiplication):

$$F_b(x, y) = \sum_{k=1}^K a_k(x, y) \cdot R_{\text{interp}}[b, k, z_i]$$

- $\hat{y}(x, y) = F_{b=4}(x, y)$ (the target $y$-band)
- $\widehat{griz}(x, y) = F_{b=0..3}(x, y)$ (rendered input bands for self-reconstruction)

---

## 7. Model 4 — Physics Model P2: Astrophysical SPS Basis

### The Step from P1 to P2:

In P1, $R$ is learned freely by gradient descent. In **P2**, we replace $R$ with a **fixed astrophysical response matrix precomputed from Stellar Population Synthesis (SPS)**.

### How the Physical Basis is Constructed:

1. Generate synthetic stellar spectra $S_k(\lambda)$ using **DSPS** or **FSPS**:
    - Varying stellar population age ($0.1$ to $13.7 \text{ Gyr}$, capped at the age of the universe at $z$).
    - Varying metallicity $\log(Z / Z_\odot) \in [-2.0, +0.5]$.
    - Star formation histories ($\tau$-models) and dust attenuation curves.
2. Convolve with Subaru HSC filter transmission curves $T_b(\lambda)$:
   $$R[b, k, z] = \frac{\int S_k\left(\frac{\lambda}{1+z}\right) T_b(\lambda) \lambda \, d\lambda}{\int T_b(\lambda) \lambda \, d\lambda}$$
3. Register in PyTorch: `self.register_buffer('R', precomputed_sps_matrix)` (NOT trainable).

<!-- <div class="success-box"> -->
> [!warning]
> <b>Scientific Significance:</b> P2 forces the network to explain the galaxy strictly by blending genuine astrophysical stellar populations!
<!-- </div> -->

---

## 8. Crucial Nuance: Composite Loss & Gradient Pathologies

The physics models (P1 and P2) optimize a composite objective:
$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{target}}(\hat{y}, y) + \lambda_{\text{input}} \mathcal{L}_{\text{input\_render}}(\widehat{griz}, griz) + \lambda_{\text{aperture}} \mathcal{L}_{\text{aperture}}$$

<div class="warning-box">
<b>THE DANGER — Gradient Imbalance:</b><br>
The self-reconstruction loss $\mathcal{L}_{\text{input\_render}}$ has 4 channels ($griz$), while $\mathcal{L}_{\text{target}}$ has only 1 channel ($y$). If activated simultaneously from epoch 0, the network will focus 80% of its gradient capacity on reconstructing the input bands, completely neglecting the $y$-band prediction!
</div>

### The Solution: Curriculum Training Schedule

We dynamically ramp up the loss weights as training progresses to ensure the model first learns the $y$-band mapping, then enforces self-consistency!

---

## 9. The 4-Stage Curriculum Training Schedule

```
  Weight (λ)
   1.0 ┼─────────────────────── λ_target = 1.0 (constant throughout)
       │                      ┌─────────────────────────────────────── λ_input = 1.0
       │                     /
   0.5 ┼                    /                 ┌─────────────────────── λ_aperture = 0.5
       │                   / (linear ramp)    │
   0.0 ┼──────────────────┴───────────────────┴───────────────────────
       0                 30                  60                     150 Epochs
            [Stage 1]          [Stage 2]               [Stage 3 & 4]
```

- **Stage 1 (Epochs 0–30):** $\lambda_{\text{target}} = 1.0, \lambda_{\text{input}} = 0.0, \lambda_{\text{aperture}} = 0.0$.
    - Network learns spatial morphology and gross flux scaling of $y$-band.
- **Stage 2 (Epochs 30–60):** $\lambda_{\text{target}} = 1.0, \lambda_{\text{input}}: 0.0 \rightarrow 1.0 \text{ (linear ramp)}$.
    - Forces the latent SED coefficient maps to faithfully reproduce input bands.
- **Stage 3 & 4 (Epochs 60–150):** $\lambda_{\text{target}} = 1.0, \lambda_{\text{input}} = 1.0, \lambda_{\text{aperture}} = 0.5$.
    - Aligns integrated central circular aperture flux with catalog magnitudes.
    - Cosine annealing learning rate schedule + gradient clipping ($\text{max\_norm} = 1.0$).

---

## 10. Summary Comparison: Models B2, B3, P1 & P2

| Specification       |   Baseline B2    |    Baseline B3 (Control)     |        Physics P1         |        Physics P2         |
| :------------------ | :--------------: | :--------------------------: | :-----------------------: | :-----------------------: |
| **Backbone**        |  Compact U-Net   |        Compact U-Net         |   Compact U-Net Encoder   |   Compact U-Net Encoder   |
| **Parameters**      |      ~2.0M       |            ~2.0M             |   ~2.0M + learnable $R$   | ~2.0M (fixed $R$ buffer)  |
| **Redshift Input**  |        No        |   Yes (FiLM at Bottleneck)   |    Yes (Renderer grid)    |    Yes (Renderer grid)    |
| **Output Channels** |     1 ($y$)      | 2 ($\mu_y, \log \sigma^2_y$) | 5 (1 target + 4 self-rec) | 5 (1 target + 4 self-rec) |
| **Spectral Basis**  |       None       |             None             | $K=8$ Learned parameters  | $K=8$ Physical SPS (DSPS) |
| **Loss Function**   |        L1        |         Gaussian NLL         |   Curriculum Composite    |   Curriculum Composite    |
| **Primary Role**    | Spatial Baseline |       Capacity Control       |    Spectral Rendering     |  Astrophysical Manifold   |

---

## 11. Photometric Evaluation Protocol (What Referees Want)

Never rely solely on PSNR or SSIM! For every model, evaluate on the 17,072 test galaxies:

1. **Aperture Photometry ($r = 15 \text{ px}$ circular aperture):**
    - $\text{Flux} = \sum_{(x-32)^2 + (y-32)^2 \le 15^2} I(x, y)$
    - $\text{NMAD}_{\text{flux}} = 1.4826 \times \text{median}\left(\left|\frac{\hat{F} - F}{F} - \text{median}\left(\frac{\hat{F}-F}{F}\right)\right|\right)$
2. **Aperture Magnitude Residuals:**
    - $m = -2.5 \log_{10}(\max(\text{Flux}, 10^{-30}))$
    - Magnitude scatter: $\sigma(\text{mag}) = 1.4826 \times \text{median}(|\Delta m - \text{median}(\Delta m)|)$
3. **Catastrophic Outlier Fraction:** Fraction of test galaxies with $|\Delta m| > 0.5 \text{ mag}$.
4. **$(z - y)$ Color Error:** $\Delta(z - y) = (z_{\text{true}} - \hat{y}) - (z_{\text{true}} - y_{\text{true}})$.
5. **Self-Reconstruction Fidelity (P1 & P2):** MAE on rendered $g, r, i, z$ vs. ground truth.

---

## 12. Master Benchmark Presentation Matrix

Fill this table across **3 random seeds** (`[42, 123, 2026]`) as mean $\pm$ standard deviation:

| Model                       | MAE ↓ | PSNR (dB) ↑ | SSIM ↑ | Flux NMAD ↓ | $\sigma(\text{mag})$ ↓ | Outlier % ↓ | $\sigma(z-y)$ ↓ | Cov68 | Cov95 |
| :-------------------------- | :---: | :---------: | :----: | :---------: | :--------------------: | :---------: | :-------------: | :---: | :---: |
| **B0 (Copy-z)**             |       |             |        |             |                        |             |                 |   —   |   —   |
| **B1 (Linear $1\times 1$)** |       |             |        |             |                        |             |                 |   —   |   —   |
| **B2 (U-Net L1)**           |       |             |        |             |                        |             |                 |   —   |   —   |
| **B3 (U-Net FiLM)**         |       |             |        |             |                        |             |                 | 0.68  | 0.95  |
| **P1 (Learned Basis)**      |       |             |        |             |                        |             |                 |   —   |   —   |
| **P2 (Physical SPS)**       |       |             |        |             |                        |             |                 |   —   |   —   |

<div class="highlight-box">
<b>The Scientific Victory Condition:</b> P2 must beat B3 on at least one primary photometric metric (Flux NMAD, $\sigma(\text{mag})$, or $\sigma(z-y)$) without destroying morphological fidelity.
</div>

---

## 13. Critical Decision Gates for Students

<div class="success-box">
<b>Gate G1 (Passed):</b> B0 and B1 executed cleanly, setting non-neural lower bounds.<br>
<b>Gate G2 (B2 vs B1):</b> B2 must significantly beat B1. If U-Net cannot beat $1\times 1$ conv, check normalization and data pipeline immediately!<br>
<b>Gate G3 (B3 Calibration):</b> Check coverage: does ~68% of ground truth fall in $\pm 1\sigma$?<br>
<b>Gate G4 (P1 Self-Reconstruction):</b> P1 must faithfully reconstruct input $griz$ (MAE < 0.05). If not, softplus or linear interpolation has vanished gradients.<br>
<b>Gate G5 (P2 vs B3):</b> Does genuine astrophysics (P2) outperform the control (B3)?
</div>

---

## 14. What If P2 Does NOT Beat B3? (Handling Negative Results)

<div class="highlight-box">
<b>An Important Lesson in Scientific Integrity:</b><br>
At $z = 0.0 - 0.4$, the wavelength gap between $z$-band (8898 Å) and $y$-band (9762 Å) is modest (~860 Å). If B3 already captures this mapping nearly perfectly:
</div>

- **It is still a fully publishable result!**
- It proves that for low-redshift mild spectral extrapolation, a capacity-matched data-driven network with scalar redshift conditioning is sufficient.
- It defines the exact regime where complex SPS modeling becomes necessary (e.g. higher redshifts $z \sim 2$ where the 4000 Å break shifts out of optical bands, or wider wavelength gaps).
- **Report all 3-seed numbers honestly. Never cherry-pick single best runs!**

---

## 15. Student Implementation Roadmap

1. **Upload the Prompt Blueprint:**
    - Provide `guidelines/claude_codebase_builder_b2_b3_p1_p2.md` to Claude.
    - Generate `src/models/`, `losses.py`, `curriculum.py`, and `scripts/generate_sps_basis.py`.
2. **Precompute the SPS Basis:**
    - Run `python scripts/generate_sps_basis.py` to create `data/sps_basis/R_bkz.pt`.
3. **Run Unit Tests:**
    - Run `pytest tests/test_architectures.py` to verify tensor dimensions and non-negativity.
4. **Train B2, B3, P1, and P2 Across 3 Seeds:**
    - Run `python scripts/train_model.py --model [b2|b3|p1|p2] --seed 42` (repeat for 123, 2026).
5. **Compile Results & Present:**
    - Run `python scripts/evaluate_matrix.py` to produce Master Benchmark plots and tables.
    - Update this slide deck with your empirical metrics and present to the research group!
