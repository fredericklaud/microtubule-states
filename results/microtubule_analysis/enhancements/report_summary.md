# Additional microtubule classification and transition analysis

Calculated from the **same frozen, held-out prediction rows** used in the four-model comparison. No retraining or new data selection.

## Balanced accuracy and multiclass MCC

| Source → target | Model | Balanced accuracy (95% CI) | MCC (95% CI) |
|---|---|---|---|
| A→A | SVM | 0.9123 [0.8908, 0.9301] | 0.8850 [0.8645, 0.9036] |
| A→A | RF | 0.9600 [0.9532, 0.9663] | 0.9313 [0.9217, 0.9418] |
| A→A | CNN | 0.9724 [0.9659, 0.9780] | 0.9580 [0.9499, 0.9655] |
| A→A | LSTM | 0.9702 [0.9624, 0.9765] | 0.9556 [0.9460, 0.9640] |
| B→B | SVM | 0.8534 [0.8396, 0.8646] | 0.8090 [0.7941, 0.8243] |
| B→B | RF | 0.9490 [0.9409, 0.9561] | 0.9107 [0.8984, 0.9223] |
| B→B | CNN | 0.9700 [0.9638, 0.9752] | 0.9510 [0.9411, 0.9594] |
| B→B | LSTM | 0.9703 [0.9635, 0.9756] | 0.9503 [0.9399, 0.9589] |
| A→B | SVM | 0.8988 [0.8783, 0.9149] | 0.8527 [0.8342, 0.8718] |
| A→B | RF | 0.9478 [0.9408, 0.9540] | 0.9033 [0.8916, 0.9147] |
| A→B | CNN | 0.9661 [0.9588, 0.9723] | 0.9451 [0.9340, 0.9550] |
| A→B | LSTM | 0.9635 [0.9564, 0.9697] | 0.9419 [0.9312, 0.9519] |
| B→A | SVM | 0.8622 [0.8474, 0.8739] | 0.8286 [0.8139, 0.8437] |
| B→A | RF | 0.9584 [0.9508, 0.9648] | 0.9323 [0.9222, 0.9428] |
| B→A | CNN | 0.9734 [0.9676, 0.9780] | 0.9576 [0.9495, 0.9647] |
| B→A | LSTM | 0.9730 [0.9669, 0.9777] | 0.9557 [0.9465, 0.9637] |

## Classification errors near true state transitions

Near means ±3 **retained samples** around a reference-state change; overlapping regions are counted once.

| Source → target | Model | Near error | Far error | Near − far | True transitions |
|---|---|---:|---:|---:|---:|
| A→A | SVM | 0.264 | 0.045 | +0.219 | 139 |
| A→A | RF | 0.218 | 0.019 | +0.200 | 139 |
| A→A | CNN | 0.190 | 0.004 | +0.187 | 139 |
| A→A | LSTM | 0.213 | 0.002 | +0.210 | 139 |
| B→B | SVM | 0.257 | 0.084 | +0.173 | 236 |
| B→B | RF | 0.207 | 0.022 | +0.185 | 236 |
| B→B | CNN | 0.138 | 0.007 | +0.131 | 236 |
| B→B | LSTM | 0.143 | 0.006 | +0.137 | 236 |
| A→B | SVM | 0.296 | 0.044 | +0.252 | 236 |
| A→B | RF | 0.231 | 0.024 | +0.207 | 236 |
| A→B | CNN | 0.167 | 0.005 | +0.162 | 236 |
| A→B | LSTM | 0.188 | 0.003 | +0.185 | 236 |
| B→A | SVM | 0.265 | 0.086 | +0.179 | 139 |
| B→A | RF | 0.211 | 0.019 | +0.193 | 139 |
| B→A | CNN | 0.177 | 0.006 | +0.171 | 139 |
| B→A | LSTM | 0.187 | 0.006 | +0.181 | 139 |

## Exact transition-event detection

Events are matched one-to-one within ±2 retained samples; both the source and destination class must match. The first retained observation cannot be scored as an event.

| Source → target | Model | Event precision | Event recall | Event F1 | TP / FP / FN |
|---|---|---:|---:|---:|---|
| A→A | SVM | 0.142 | 0.640 | 0.232 | 89 / 538 / 50 |
| A→A | RF | 0.262 | 0.770 | 0.391 | 107 / 302 / 32 |
| A→A | CNN | 0.566 | 0.770 | 0.652 | 107 / 82 / 32 |
| A→A | LSTM | 0.648 | 0.770 | 0.704 | 107 / 58 / 32 |
| B→B | SVM | 0.112 | 0.525 | 0.184 | 124 / 988 / 112 |
| B→B | RF | 0.252 | 0.712 | 0.372 | 168 / 499 / 68 |
| B→B | CNN | 0.582 | 0.839 | 0.688 | 198 / 142 / 38 |
| B→B | LSTM | 0.592 | 0.847 | 0.697 | 200 / 138 / 36 |
| A→B | SVM | 0.142 | 0.513 | 0.223 | 121 / 730 / 115 |
| A→B | RF | 0.250 | 0.733 | 0.373 | 173 / 519 / 63 |
| A→B | CNN | 0.590 | 0.788 | 0.675 | 186 / 129 / 50 |
| A→B | LSTM | 0.611 | 0.780 | 0.685 | 184 / 117 / 52 |
| B→A | SVM | 0.096 | 0.590 | 0.164 | 82 / 776 / 57 |
| B→A | RF | 0.253 | 0.734 | 0.376 | 102 / 301 / 37 |
| B→A | CNN | 0.545 | 0.835 | 0.659 | 116 / 97 / 23 |
| B→A | LSTM | 0.562 | 0.849 | 0.676 | 118 / 92 / 21 |

### Interpretation restrictions

- This is a **secondary diagnostic analysis** on the existing simulated test sets.
- Transition events are inferred from *state-label changes*, not measured   separately from microscopy or verified using simulator-internal events.
- Rare transitions (especially rescue) may have insufficient support;   missing/undefined scores are reported as NA, never interpreted as perfect.
- The first 15 trajectory observations were excluded in the main evaluation.   Transitions crossing this boundary cannot be assessed here.
- Model-predicted label flicker can generate extra transitions and lower   event precision despite strong observation-level macro-F1.
- Balanced accuracy and MCC CIs resample the same 30 complete test   trajectories; they do not establish experimental generalization.
- Hyperparameters and event tolerances were not selected to optimize   held-out event scores. All results are exploratory and uncorrected   for multiple comparisons.

Outputs in this folder are ready for scientific reporting.
