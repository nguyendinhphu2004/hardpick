# Vendored: Faiss `contrib/e_means` (e-means, Meta FAIR)

- Source: https://github.com/facebookresearch/faiss/tree/main/contrib/e_means (official Meta repository)
- Commit: b36ac6d7a4bd5576c74bb2e980c7af06aa3c5d76 (2026-12-08). Fetched 2026-12-09 by sparse git clone.
- License: MIT (LICENSE copied from the repository root).
- Paper: Bessa et al., "e-means: outperforming k-means (in one-tenth the epochs)", arXiv 2611.09501.
- Files are UNMODIFIED; only the `figure/` folder (README images) was left out.
- Used through `src/hardsel/selection/emeans.py`, which loads `e_means_torch` without running this package's
  `__init__.py` (that one imports the compiled `faiss` package, which the PyTorch path does not need).
