# CSE 555 – Statistical Data Analysis — Final Project

**Author:** Cemal Özçelik — 244201001110
**Dataset:** UCI Wine Recognition (178 samples, 13 numerical features, 3 cultivars)

This repository contains the final project for the Statistical Data Analysis
course. The whole study is in a single Jupyter notebook, with every code cell
and its output (figures and printed results) already embedded, so it can be
read top to bottom without re-running anything.

## Contents

| File | Description |
|------|-------------|
| `analysis.ipynb` | The full analysis — all 8 items, with embedded plots and outputs |
| `report.pdf` | The written report (academic format) |

## Dataset

The Wine Recognition dataset (Forina *et al.*, UCI ML Repository) is a chemical
analysis of wines grown in one Italian region by three different cultivars.
Each of the 178 samples is described by 13 continuous features (alcohol,
malic acid, ash, flavanoids, proline, …). Class distribution: 59 / 71 / 48.

## What the notebook does (the 8 items)

1. **Boxplots + outlier detection** — boxplot of every feature; Tukey
   1.5×IQR rule flags 21 outliers across 7 features; cleaned by median
   winsorisation.
2. **Correlation analysis** — feature–feature Pearson matrix and
   feature–class correlation (`flavanoids` highest at |r| = 0.847).
3. **z-score + Fisher distance** — per-feature Fisher discriminant ratio;
   top features are `flavanoids` (2.67), `proline` (2.38), `od280/od315` (2.17).
4. **PCA + Fisher per component** — Fisher of each PC vs. its eigenvalue;
   PC1 reaches F = 4.01 (above the best raw feature); Pearson(λ, F) = 0.95.
5. **PCA scatter** — projection onto the top-2 vs. bottom-2 eigenvectors.
6. **LDA to 2-D** — compared with PCA using the trace-Fisher criterion
   (12.00 vs. 7.10) and the silhouette score (0.65 vs. 0.54).
7. **Clustering / embedding** — K-Means and DBSCAN on the first 2 PCs,
   t-SNE and SOM on the original z-scored data (K-Means ARI = 0.947).
8. **Two-sample t-test** — Welch t-test on `flavanoids` (class_0 vs. class_1)
   with samples of 36 and 64; H₀ rejected with p < 10⁻¹¹ in both cases.

## Running it yourself

```bash
pip install numpy pandas matplotlib scikit-learn scipy seaborn minisom
jupyter notebook analysis.ipynb
```

The notebook loads the dataset directly from `sklearn.datasets.load_wine`,
so no manual download is needed. A fixed random seed (`42`) makes the
results reproducible.
