# Evaluation Comparison on Split `T` (Baseline: `rnd-s0-s0`, n_boot=1000)

| Model / Selection | mAP@[.5:.95] | AP50 | AP_small | AP_rare | Night mAP | Rain/Snow mAP | Δ vs Base (pp) | 95% Boot CI | p(Δ≤0) | Night 95% CI |
|---|---|---|---|---|---|---|---|---|---|---|
| `rnd-s0-s0` | 0.2753 | 0.5006 | 0.0903 | 0.1703 | 0.2519 | 0.2716 | 0.00 | — | — | — |
| `cb-strat-qbc-div-s0` | 0.2860 | 0.5142 | 0.0971 | 0.1828 | 0.2572 | 0.2738 | +1.07 | [+0.73, +1.39] | 0.0000 | [-0.17, +1.24] |

### Statistical Significance Verdict (α = 0.05)
- `cb-strat-qbc-div-s0` vs `rnd-s0-s0`: mean Δ = +1.06 pp, CI95 = [+0.73, +1.39] pp, p(Δ≤0) = 0.0000 | Night CI95: [-0.17, +1.24] pp → **Statistically significant (CI95 > 0, α=0.05)** — Đạt ý nghĩa thống kê
