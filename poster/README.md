# Poster

Final poster (#29) for the CS 6180 poster session: [poster_29.pdf](poster_29.pdf), 36 × 24 in, built from the course template.

## Rebuild

```sh
python poster/make_figures.py                                  # figures/*.pdf, *.png and numbers.md
python poster/build_poster.py TEMPLATE.pptx poster_29.pptx     # fills the course template
```

- `make_figures.py` reads only committed files: `results/round4/eval-*/metrics.json`, `results/round5/eval-*/metrics.json`, `results/round5/symmetry.json`, the Experiment 2 DeepONet in `results/deeponet_plateau/11638570/`, and one stored field cropped from `results/pca_gp/11601747/dataset-examples.png`. It needs matplotlib, numpy, scipy and Pillow. Every plotted value is listed in [figures/numbers.md](figures/numbers.md).
- `build_poster.py` needs python-pptx and Pillow. It keeps the template's title and author placeholders, lays out the text and figures in the three columns, and measures text heights with the macOS Arial font files to check that each column fits. The course template itself is not in the repository. The PDF was exported from the .pptx with Microsoft PowerPoint.
- [content.md](content.md) is the text draft the poster was written from. The final wording is in `build_poster.py`.

## Figures

| File | Shows |
|---|---|
| `0_task` | Microstrip cross-section with the four inputs, and one stored E_y and E_z field |
| `1_model_comparison` | Test and extrapolation error of eight models (mean over 3 seeds) |
| `2_symmetry_pairs` | The same network with and without built-in mirror symmetry, paired by seed |
| `3_data_efficiency` | Error against the share of training designs used |
| `4_error_floor` | Per-design error against data asymmetry, and each model's error split into symmetric and antisymmetric parts |
| `5_architectures` | Schematics of the U-Net, the residual diffusion / flow models and the DeepONet, drawn from the model code |
