# High-Dimensional Image Compression Engine: PCA from Scratch (EVD vs. SVD)

A pure NumPy implementation of Principal Component Analysis (PCA) built from scratch—without `scikit-learn`—comparing **Eigenvalue Decomposition (EVD)** of the covariance matrix against direct **Singular Value Decomposition (SVD)** on the Fashion-MNIST dataset (`60,000 × 784`).

---

## Key Highlights & Results

* **Mathematical Equivalence Verified:** Proved empirically and numerically (`np.allclose(..., atol=1e-4)`) that singular values ($S$) and covariance eigenvalues ($\lambda$) satisfy:
  $$\lambda = \frac{S^2}{n - 1}$$
* **89% Dimensionality Reduction:** Retained **90% of cumulative variance** using just **84 principal components** (down from 784 raw pixels), verified against `sklearn.decomposition.PCA`.
* **Preprocessing Decision:** Used column-wise mean centering ($X - \mu$) without variance standardization so dead/low-variance corner pixels do not amplify background noise.

---

## EVD vs. SVD Empirical Speed Benchmark

Tested across subsets of centered Fashion-MNIST ($d = 784$ features):

| Sample Size ($n$) | EVD Time (`cov` + `eigh`) | SVD Time (`full_matrices=False`) | Faster Method |
| :--- | :---: | :---: | :---: |
| **10,000** | `0.66s` | `3.59s` | EVD (~5.5x) |
| **30,000** | `0.97s` | `6.95s` | EVD (~7.1x) |
| **60,000** | `1.64s` | `10.60s` | EVD (~6.5x) |

**Engineering Takeaway ($n \gg d$ vs. $d \gg n$):**
* When **$n \gg d$** (`60,000 × 784`), EVD compresses the data into a compact $784 \times 784$ covariance matrix first, making it ~6.5x faster than factorizing the full $60,000 \times 784$ matrix via SVD.
* When **$d \gg n$** (e.g., high-resolution images with few samples), SVD avoids constructing a massive $d \times d$ covariance matrix and provides superior numerical stability.

---

## Quickstart: `CustomPCA` Usage

```python
import numpy as np
from src.pca_engine import CustomPCA

# Fit PCA using either 'evd' or 'svd'
pca = CustomPCA(n_components=84, method="svd").fit(X_train)

# Compress (60000, 784) -> (60000, 84)
Z = pca.transform(X_train)

# Reconstruct back to pixel space (60000, 784)
X_reconstructed = pca.inverse_transform(Z)

print(f"Variance Retained: {pca.explained_variance_ratio_.sum() * 100:.2f}%")

```
---

## Repository Structure

```text
pca-evd-svd-engine/
├── notebooks/
│   ├── 01_eda_and_preprocessing.ipynb          # Dataset exploration & mean centering
│   ├── 02_pca_evd_from_scratch.ipynb           # Covariance matrix, eigh, & Scree plot
│   ├── 03_pca_svd_from_scratch.ipynb           # Direct SVD & EVD equivalence checks
│   └── 04_benchmark_and_reconstruction.ipynb   # Runtime benchmark, multi-k grid, & sklearn check
├── src/
│   ├── __init__.py
│   └── pca_engine.py                           # Reusable CustomPCA class (EVD & SVD backends)
├── test.py                                     # End-to-end verification script
├── requirements.txt
└── README.md
```

## Setup

```bash 
pip install -r requirements.txt
python test.py
```