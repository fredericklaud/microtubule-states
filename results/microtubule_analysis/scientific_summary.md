# Microtubule four-model evaluation: trajectory-level uncertainty

All scores use the same held-out time points for each target regime.
Each 95% percentile bootstrap interval resamples **30 complete test trajectories** 
with replacement, preserving temporal dependence within trajectories. 
Paired model differences use identical trajectory draws.

## Test macro-F1 (95% trajectory-bootstrap CI)

| Training → test | Model | Macro-F1 | 95% CI |
|---|---|---:|---:|
| A → A | SVM | 0.9240 | [0.9067, 0.9375] |
| A → A | RF | 0.9581 | [0.9499, 0.9654] |
| A → A | CNN | 0.9741 | [0.9679, 0.9792] |
| A → A | LSTM | 0.9722 | [0.9651, 0.9778] |
| B → B | SVM | 0.8671 | [0.8556, 0.8757] |
| B → B | RF | 0.9437 | [0.9345, 0.9516] |
| B → B | CNN | 0.9689 | [0.9625, 0.9744] |
| B → B | LSTM | 0.9684 | [0.9613, 0.9741] |
| A → B | SVM | 0.9042 | [0.8866, 0.9182] |
| A → B | RF | 0.9391 | [0.9297, 0.9475] |
| A → B | CNN | 0.9652 | [0.9577, 0.9719] |
| A → B | LSTM | 0.9625 | [0.9552, 0.9688] |
| B → A | SVM | 0.8782 | [0.8659, 0.8871] |
| B → A | RF | 0.9584 | [0.9503, 0.9654] |
| B → A | CNN | 0.9739 | [0.9677, 0.9785] |
| B → A | LSTM | 0.9727 | [0.9656, 0.9779] |

## Paired differences in macro-F1 (95% CI)

| Training → test | Comparison | Difference | 95% CI |
|---|---|---:|---:|
| A → A | CNN − RF | +0.0159 | [+0.0112, +0.0211] |
| A → A | LSTM − RF | +0.0141 | [+0.0089, +0.0200] |
| A → A | CNN − LSTM | +0.0018 | [-0.0007, +0.0043] |
| A → A | RF − SVM | +0.0341 | [+0.0211, +0.0496] |
| B → B | CNN − RF | +0.0252 | [+0.0207, +0.0300] |
| B → B | LSTM − RF | +0.0247 | [+0.0200, +0.0295] |
| B → B | CNN − LSTM | +0.0005 | [-0.0014, +0.0025] |
| B → B | RF − SVM | +0.0766 | [+0.0668, +0.0883] |
| A → B | CNN − RF | +0.0261 | [+0.0208, +0.0316] |
| A → B | LSTM − RF | +0.0234 | [+0.0175, +0.0293] |
| A → B | CNN − LSTM | +0.0027 | [-0.0007, +0.0058] |
| A → B | RF − SVM | +0.0349 | [+0.0232, +0.0481] |
| B → A | CNN − RF | +0.0155 | [+0.0116, +0.0201] |
| B → A | LSTM − RF | +0.0144 | [+0.0096, +0.0194] |
| B → A | CNN − LSTM | +0.0012 | [-0.0009, +0.0035] |
| B → A | RF − SVM | +0.0802 | [+0.0689, +0.0932] |

## Interpretation limits

- The 30 test trajectories are the resampling units, not individual time points.
- These intervals describe variation over the held-out simulated trajectory set;   they do not measure real-world biological generalization or training-seed uncertainty.
- All regimes originate from one synthetic simulator with differing rescue rates.
- CNN/LSTM use 16-step inputs, whereas RF/SVM use current, engineered causal features;   any advantage cannot be assigned to architecture alone.
- No multiple-testing correction is applied to exploratory paired comparisons.

Outputs: `uncertainty_metrics.csv`, `paired_differences.csv`, and PNG/PDF figures.
