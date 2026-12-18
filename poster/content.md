# Poster draft: text and layout

Landscape, 36 × 24 in, staff template. Four columns. The figures come from `figures/*.pdf` (made by `make_figures.py`); every number below is in `figures/numbers.md` or in the repository README. Results were frozen on 2026-12-08 at 12:00.

Team 17, so the poster number is 29 (team number + 12).

---

## Title band

**Microstrip Field Diffusion: when does a generative model beat regression, and what limits both?**

Haoran Lyu, Chang Chen · Advisor: Jiaji Huang · CS 6180 Foundations of Generative AI · Poster #29

---

## Column 1: Task and models

### The task
A microstrip is a copper trace on a dielectric board above a ground plane. From four design numbers (substrate height h, width ratio w/h, trace thickness t, permittivity ε_r), predict the two-channel electric field (E_y, E_z) on a 64 × 128 grid. 9,789 solver designs: 7,048 train, 881 validation, 881 test (in range), 979 extrapolation (outside the training range).

*[Small schematic: trace, substrate, ground plane, field box. Reuse the proposal figure.]*

### Metric
Relative L2 error of the field over valid pixels, per design, averaged. We also report error within 3 pixels of the trace (edge) and of the spatial gradient.

### Models (one training protocol for all)
- **U-Net regression**: 5.6 M parameters, design vector in, field out.
- **Diffusion (DDPM)** and **flow matching**: generate the residual on top of a frozen regression U-Net (4R); 8 draws averaged.
- **DeepONet**: a branch network encodes the design and a trunk network encodes (y, z). We tried plain, Fourier, geometry and POD trunks, from 67 K to 7.4 M parameters.
- **Mirror symmetry**: the trace is centred, so the true field has E_y odd and E_z even in y. The *symmetric* variants build this in by projecting the output.

Protocol: 220,500 AdamW updates, warmup + cosine, EMA 0.999. The checkpoint is chosen on validation MSE only; held-out splits are scored once, over 3 training seeds.

---

## Column 2: Which model wins?

**Figure 1** (`1_model_comparison.pdf`)

Caption: *Mean over 3 training seeds (lines: seed range). The same training protocol brings every family to about 2.5–2.9% on test. Built-in symmetry lets DeepONet match the U-Net on extrapolation (0.68% vs 0.69%).*

### Takeaways
- **The training protocol and enough capacity matter most.** Under this protocol, the 4R U-Net architecture drops from 2.87% to 2.54%. DeepONets with 0.5 M parameters or more reach 2.7%, against 5.76% for the Experiment 2 DeepONet. That 67 K network itself stays near 9% when retrained this way, because it underfits.
- **Generative ≈ regression + sampling noise.** On test, the K-draw error of diffusion and flow fits a + b/K, where a is the regression error. One draw is worse than regression; eight draws only close the gap, at about 60 × the cost.
- **The exception is extrapolation.** Flow matching on 4R has the lowest extrapolation error of all models: 0.52% with 8 draws, and 0.64% with a single draw.

---

## Column 3: Symmetry and data

**Figure 2** (`2_symmetry_pairs.pdf`)

Caption: *The same network with and without built-in mirror symmetry, paired by training seed. On extrapolation, DeepONet improves by 25% (edge error by 30%) and the U-Net by 5% (edge error by 10%). Test error does not change.*

**Figure 3** (`3_data_efficiency.pdf`)

Caption: *Fixed nested subsets of the training designs, with every run given the same 220,500 updates. The symmetric DeepONet trained on 50% of the data matches the unconstrained DeepONet trained on all of it on extrapolation (0.91% vs 0.90%). The U-Net loses only 7% accuracy with a quarter of the data.*

---

## Column 4: A floor in the data

**Figure 4** (`4_error_floor.pdf`)

Caption: *Left: per test design, the U-Net error tracks how much the stored field breaks the mirror symmetry (Spearman ρ = 0.96). Right: each model's error splits into a symmetric and an antisymmetric part. The antisymmetric part is as large as the data's own asymmetry (1.24%), and no model learns more than 6% of it.*

### What this means
- About 1.2% of the test error cannot be learned from the four design inputs; it behaves like solver noise.
- The extrapolation designs are much cleaner (0.21% asymmetry), so models score lower there, and building in the symmetry helps.

### Conclusions
1. Under one protocol, regression U-Nets, DeepONets and residual generative models end within 0.4 points of each other on test (2.5–2.9%).
2. Generative models pay off only where regression is uncertain. Flow matching on a regression base is the best extrapolator.
3. Building physical symmetry into the model is worth about twice the training data for DeepONet.
4. Part of the remaining error is in the data, not the models.

### Limitations
- The data-efficiency subsets use 1–3 seeds.
- The symmetry analysis assumes the solver's true field is exactly mirror-symmetric.
- Experiment 2 is a single run.

*[Footer: repository URL, QR code, acknowledgments: course staff for the data, Northeastern Explorer HPC.]*
