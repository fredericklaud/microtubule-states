# Literature-guided microtubule simulation regimes

**Project:** Microtubule dynamic-state classification (growing / paused / shortening)  
**Reference date:** 2026-12-04  
**Dataset location:** `datasets/literature_guided_200/`

## 1. What the two conditions mean

**Regime A — Moderate rescue** (`regime_A`): A simulated microtubule population with rescue hazard **0.50 min⁻¹**. This is an **exploratory modeling choice**, not a measurement claimed from the cited experiments. It provides a less frequently rescued comparison condition.

**Regime B — High rescue** (`regime_B`): The same simulator, but with rescue hazard **2.64 min⁻¹**, motivated by the rescue frequency of **0.044 s⁻¹** reported for microtubules in **newt lung epithelial cells** by Cassimeris et al. (1988) [2]. It generates more shortening-to-growth transitions.

**Important:** These are **two simulation regimes, not two different experimentally measured cell types or treatments**. Both use a simplified, literature-informed *hybrid* model. Only the configured rescue rate differs between A and B.

## 2. Transition-rate parameters and sources

| Parameter (`SimulatorConfig`) | Regime A | Regime B | Origin / interpretation |
|---|---:|---:|---|
| `pause_exit_mode` | `literature` | `literature` | Project's empirical, three-state transition implementation |
| `pause_rate_per_min` (growth → pause) | 1.20 min⁻¹ | 1.20 min⁻¹ | Grigoriev et al. (2006), **control Swiss 3T3 fibroblasts**, Table I [1] |
| `pause_to_growth_rate_per_min` | 2.10 min⁻¹ | 2.10 min⁻¹ | Grigoriev et al. (2006), control, Table I [1] |
| `pause_to_shortening_rate_per_min` | 0.90 min⁻¹ | 0.90 min⁻¹ | Grigoriev et al. (2006), control, Table I [1] |
| `rescue_rate_per_min` (shortening → growth) | **0.50 min⁻¹** | **2.64 min⁻¹** | **A:** chosen moderate-rescue scenario; **B:** Cassimeris et al. (1988), **0.044 s⁻¹ × 60 = 2.64 min⁻¹** [2] |

The Grigoriev study also reports other rates (e.g., shortening → growth **5.7 min⁻¹** in its control cells); those were **not** adopted as the A rescue setting. Its measured growth and shortening speeds were likewise **not** directly copied into our simulator. [1]

## 3. Shared simulator settings (identical in A and B)

These are the **actual values recorded in both exported manifests**, retained from the project's simulation configuration rather than claimed as direct measurements from [1] or [2].

| Category | Parameter | Value |
|---|---|---:|
| Time | `duration_min`; `dt_min` | 15.0 min; 0.01 min (0.6 s) |
| Initial geometry | `initial_length_um`; `initial_cap_um` | 0.50 µm; 0.20 µm |
| Growth/shortening | `growth_alpha_um_per_min_per_micromolar`; `shortening_rate_um_per_min` | 2.50; 20.0 µm/min |
| GTP-cap dynamics | `hydrolysis_rate_um_per_min`; `critical_tubulin_micromolar` | 6.0 µm/min; 2.0 µM |
| GTP supply | `mean_gtp_tubulin_micromolar`; `gtp_oscillation_amplitude_micromolar`; `gtp_oscillation_period_min`; `gtp_phase_rad` | 4.4 µM; 1.2 µM; 4.0 min; 0.0 rad |
| Noise | `gtp_noise_sd_micromolar`; `measurement_noise_sd_um` | 0.05 µM; 0.05 µm |

**Implementation note:** The literature-mode rescue rule and cap reformation are empirical simulation approximations. A configured stochastic hazard does not guarantee identical observed transition frequencies in a finite sample. Neither regime is a fully calibrated molecular or cell-specific model.

## 4. Exported datasets and reproducible comparison

| Export | Regime A | Regime B |
|---|---:|---:|
| Trajectories | 200 | 200 |
| Observations | 56,436 | 77,515 |
| Trajectory-level split (train / validation / test) | 140 / 30 / 30 | 140 / 30 / 30 |
| Actual batch seed rule | `1000 + trajectory_index` | `1000 + trajectory_index` |
| Split seed | 602 | 602 |
| Files | `regime_A/{train,validation,test,trajectories}.csv`, `manifest.json` | `regime_B/{train,validation,test,trajectories}.csv`, `manifest.json` |

The *same trajectory-ID membership* is used for each split across A and B. Train and evaluate each regime separately first; for cross-regime testing, **never train on a trajectory ID assigned to validation/test**, even under the other regime. The manifests' `base_seed=1000` governs batch generation; their `simulator_config_base.seed=42` is a **config-template value** and should not be mistaken for the actual first trajectory seed.

## 5. Primary references and interpretation

1. **Grigoriev, I., Borisy, G., & Vorobjev, I. (2006).** Regulation of microtubule dynamics in 3T3 fibroblasts by Rho family GTPases. *Cell Motility and the Cytoskeleton, 63*(1), 29–40. **Table I** reports control-cell transition frequencies: growth → pause 1.2 min⁻¹, pause → growth 2.1 min⁻¹, and pause → shortening 0.9 min⁻¹. https://doi.org/10.1002/cm.20107
2. **Cassimeris, L., Pryer, N. K., & Salmon, E. D. (1988).** Real-time observations of microtubule dynamic instability in living cells. *Journal of Cell Biology, 107*(6), 2223–2231. Reports newt-lung-epithelium rescue frequency **0.044 s⁻¹ = 2.64 min⁻¹**. https://doi.org/10.1083/jcb.107.6.2223
3. **Keller, P. J., et al. (2008).** Three-dimensional microtubule behavior in Xenopus egg extracts reveals four dynamic states and state-dependent elastic properties. *Biophysical Journal, 95*(3), 1474–1486. Provides **conceptual context** for explicit pause states; **not** the numerical source of our two rescue settings. https://doi.org/10.1529/biophysj.107.128223

**Appropriate claim:** “We evaluated three-state microtubule classifiers on two literature-informed synthetic regimes differing only in rescue hazard.”  
**Avoid:** “Regime A and Regime B reproduce two experimentally calibrated biological conditions.”
