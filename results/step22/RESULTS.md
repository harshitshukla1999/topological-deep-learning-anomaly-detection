# Final results - Topological Deep Learning for Anomaly Detection in Complex Networks

Generated on 2026-11-28 by `experiments/e11_final_results.py` from `results/*/runs.csv`. Do not edit by hand: re-run the script instead.

## Dataset (SMD, 4 machines)

| machine | channels | sensors kept | train steps | test steps | anomaly ratio | events graded | machine-wide events |
| --- | --- | --- | --- | --- | --- | --- | --- |
| machine-1-1 | 38 | 30 | 28479 | 28479 | 0.0946 | 8 | 1 |
| machine-1-2 | 38 | 33 | 23694 | 23694 | 0.0229 | 10 | 0 |
| machine-2-1 | 38 | 33 | 23693 | 23694 | 0.0494 | 13 | 1 |
| machine-3-1 | 38 | 30 | 28700 | 28700 | 0.0107 | 4 | 1 |

## Sensor complex used by Branch B (k = 3, fit split only)

| machine | sensors | edges (k = 3) | triangles |
| --- | --- | --- | --- |
| machine-1-1 | 30 | 74 | 52 |
| machine-1-2 | 33 | 72 | 43 |
| machine-2-1 | 33 | 75 | 51 |
| machine-3-1 | 30 | 70 | 41 |

## Detection: AUPRC (mean ± std over seeds)

| model | seeds | M1-1 | M1-2 | M2-1 | M3-1 | mean |
| --- | --- | --- | --- | --- | --- | --- |
| Isolation Forest | 3 | 0.356 ± 0.016 | 0.333 ± 0.008 | 0.320 ± 0.021 | 0.305 ± 0.029 | 0.328 |
| PCA | 1 | 0.467 | 0.212 | 0.149 | 0.679 | 0.377 |
| GDN | 3 | 0.746 ± 0.043 | 0.161 ± 0.030 | 0.202 ± 0.032 | 0.522 ± 0.065 | 0.408 |
| HLSAD | 1 | 0.072 | 0.018 | 0.045 | 0.007 | 0.035 |
| Branch A | 3 | 0.458 ± 0.003 | 0.153 ± 0.004 | 0.119 ± 0.001 | 0.272 ± 0.032 | 0.250 |
| Branch B | 3 | 0.310 ± 0.025 | 0.100 ± 0.002 | 0.193 ± 0.010 | 0.178 ± 0.020 | 0.195 |
| Fusion A+B | 3 | 0.490 ± 0.008 | 0.156 ± 0.001 | 0.193 ± 0.004 | 0.316 ± 0.033 | 0.289 |

## Detection: ROC-AUC (mean ± std over seeds)

| model | seeds | M1-1 | M1-2 | M2-1 | M3-1 | mean |
| --- | --- | --- | --- | --- | --- | --- |
| Isolation Forest | 3 | 0.837 ± 0.006 | 0.940 ± 0.004 | 0.806 ± 0.006 | 0.612 ± 0.018 | 0.799 |
| PCA | 1 | 0.851 | 0.844 | 0.609 | 0.831 | 0.784 |
| GDN | 3 | 0.933 ± 0.011 | 0.857 ± 0.008 | 0.719 ± 0.016 | 0.906 ± 0.005 | 0.854 |
| HLSAD | 1 | 0.397 | 0.405 | 0.426 | 0.283 | 0.378 |
| Branch A | 3 | 0.866 ± 0.001 | 0.828 ± 0.008 | 0.640 ± 0.002 | 0.757 ± 0.010 | 0.773 |
| Branch B | 3 | 0.773 ± 0.017 | 0.803 ± 0.016 | 0.723 ± 0.011 | 0.954 ± 0.006 | 0.813 |
| Fusion A+B | 3 | 0.889 ± 0.005 | 0.864 ± 0.007 | 0.742 ± 0.007 | 0.925 ± 0.028 | 0.855 |

## Localization: HitRate@100% (mean ± std over seeds)

| model | seeds | M1-1 | M1-2 | M2-1 | M3-1 | mean |
| --- | --- | --- | --- | --- | --- | --- |
| PCA | 1 | 0.509 | 0.666 | 0.206 | 0.617 | 0.499 |
| GDN | 3 | 0.668 ± 0.032 | 0.521 ± 0.146 | 0.428 ± 0.023 | 0.719 ± 0.049 | 0.584 |
| Branch A | 3 | 0.819 ± 0.035 | 0.695 ± 0.003 | 0.560 ± 0.004 | 0.822 ± 0.075 | 0.724 |
| Branch B | 3 | 0.603 ± 0.036 | 0.422 ± 0.015 | 0.387 ± 0.007 | 0.372 ± 0.011 | 0.446 |
| Fusion A+B | 3 | 0.816 ± 0.031 | 0.693 ± 0.010 | 0.566 ± 0.016 | 0.738 ± 0.020 | 0.703 |

## Localization: HitRate@150% (mean ± std over seeds)

| model | seeds | M1-1 | M1-2 | M2-1 | M3-1 | mean |
| --- | --- | --- | --- | --- | --- | --- |
| PCA | 1 | 0.674 | 0.763 | 0.274 | 0.796 | 0.627 |
| GDN | 3 | 0.792 ± 0.028 | 0.661 ± 0.109 | 0.585 ± 0.023 | 0.919 ± 0.058 | 0.739 |
| Branch A | 3 | 0.897 ± 0.016 | 0.814 ± 0.007 | 0.685 ± 0.016 | 1.000 ± 0.000 | 0.849 |
| Branch B | 3 | 0.798 ± 0.020 | 0.498 ± 0.005 | 0.510 ± 0.008 | 0.576 ± 0.026 | 0.595 |
| Fusion A+B | 3 | 0.903 ± 0.008 | 0.819 ± 0.006 | 0.697 ± 0.008 | 0.911 ± 0.051 | 0.832 |

## Day 4 criteria F1-F4 (declared in step 15, judged on test data)

| criterion | compares | M1-1 | M1-2 | M2-1 | M3-1 | holds on | verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| F1 | fused AUPRC vs best branch | 0.490 vs 0.458 ✓ | 0.156 vs 0.153 ✓ | 0.193 vs 0.193 ✗ | 0.316 vs 0.272 ✓ | 3 of 4 | HOLDS |
| F2 | fused Hit@100% vs Branch A Hit@100% | 0.816 vs 0.819 ✓ | 0.693 vs 0.695 ✓ | 0.566 vs 0.560 ✓ | 0.738 vs 0.822 ✗ | 3 of 4 | HOLDS |
| F3 | fused AUPRC vs fused, no triangles | 0.490 vs 0.494 ✗ | 0.156 vs 0.164 ✗ | 0.193 vs 0.202 ✗ | 0.316 vs 0.347 ✗ | 0 of 4 | does not hold |
| F4 | fused AUPRC vs fused, rewired | 0.490 vs 0.488 ✓ | 0.156 vs 0.173 ✗ | 0.193 vs 0.225 ✗ | 0.316 vs 0.332 ✗ | 1 of 4 | does not hold |

Claims allowed by these verdicts (rules declared in step 15, `src/criteria.py`):

- Combining relation-level and sensor-level scores helps; the triangles themselves are not shown to matter.
- Fusion keeps Branch A's localization quality.

## Topology tests: triangles removed (step 17) and random pairs (step 18)

| machine | B val error: full | no triangles | B gain vs usual: real | rewired | fused AUPRC: full | no triangles | rewired |
| --- | --- | --- | --- | --- | --- | --- | --- |
| machine-1-1 | 0.0161 | 0.0294 | 68.2% | 57.6% | 0.490 | 0.494 | 0.488 |
| machine-1-2 | 0.0199 | 0.0284 | 55.1% | 17.1% | 0.156 | 0.164 | 0.173 |
| machine-2-1 | 0.0154 | 0.0222 | 52.0% | 18.7% | 0.193 | 0.202 | 0.225 |
| machine-3-1 | 0.0140 | 0.0251 | 67.1% | 43.4% | 0.316 | 0.347 | 0.332 |

## Localization event by event (step 20, post-hoc, Hit@100%)

| events | model | vs | better / equal / worse | mean difference | 95% bootstrap CI | Wilcoxon p |
| --- | --- | --- | --- | --- | --- | --- |
| all events | Branch A | GDN | 24 / 5 / 6 | +0.145 | [+0.080, +0.215] | 0.0001 |
| all events | Fusion A+B | GDN | 23 / 6 / 6 | +0.136 | [+0.069, +0.207] | 0.0007 |
| all events | Branch A | PCA | 24 / 6 / 5 | +0.234 | [+0.131, +0.339] | 0.0006 |
| all events | GDN | PCA | 23 / 1 / 11 | +0.089 | [-0.016, +0.191] | 0.0575 |
| all events | Branch A | Fusion A+B | 5 / 26 / 4 | +0.009 | [-0.010, +0.033] | 1.0000 |
| without machine-wide | Branch A | GDN | 22 / 5 / 5 | +0.154 | [+0.082, +0.231] | 0.0003 |
| without machine-wide | Fusion A+B | GDN | 21 / 6 / 5 | +0.144 | [+0.070, +0.220] | 0.0014 |
| without machine-wide | Branch A | PCA | 22 / 5 / 5 | +0.252 | [+0.144, +0.365] | 0.0007 |
| without machine-wide | GDN | PCA | 21 / 1 / 10 | +0.098 | [-0.016, +0.206] | 0.0571 |
| without machine-wide | Branch A | Fusion A+B | 5 / 23 / 4 | +0.010 | [-0.011, +0.036] | 1.0000 |

## Robustness: detection AUPRC under degraded test data (seed 0; share of clean kept)

| model | clean | noise 0.25 | noise 0.5 | missing 10% | missing 25% |
| --- | --- | --- | --- | --- | --- |
| Branch A | 0.246 | 0.223 (91%) | 0.181 (74%) | 0.242 (99%) | 0.249 (101%) |
| Branch B | 0.201 | 0.036 (18%) | 0.034 (17%) | 0.160 (79%) | 0.110 (55%) |
| Fusion A+B | 0.279 | 0.071 (26%) | 0.064 (23%) | 0.260 (93%) | 0.219 (78%) |
| GDN | 0.373 | 0.352 (95%) | 0.271 (73%) | 0.327 (88%) | 0.370 (99%) |
| PCA | 0.377 | 0.372 (99%) | 0.365 (97%) | 0.358 (95%) | 0.373 (99%) |

## Robustness: localization Hit@100% under degraded test data (seed 0)

| model | clean | noise 0.25 | noise 0.5 | missing 10% | missing 25% |
| --- | --- | --- | --- | --- | --- |
| Branch A | 0.726 | 0.672 (92%) | 0.634 (87%) | 0.708 (98%) | 0.724 (100%) |
| Branch B | 0.428 | 0.224 (52%) | 0.209 (49%) | 0.289 (67%) | 0.278 (65%) |
| Fusion A+B | 0.697 | 0.478 (69%) | 0.376 (54%) | 0.485 (70%) | 0.365 (52%) |
| GDN | 0.599 | 0.539 (90%) | 0.525 (88%) | 0.593 (99%) | 0.580 (97%) |
| PCA | 0.499 | 0.500 (100%) | 0.511 (102%) | 0.530 (106%) | 0.521 (104%) |

## Stability across seeds (mean over machines of the std over seeds)

| model | AUPRC std over seeds | Hit@100% std over seeds |
| --- | --- | --- |
| Isolation Forest | 0.019 | - |
| GDN | 0.042 | 0.063 |
| Branch A | 0.010 | 0.029 |
| Branch B | 0.014 | 0.018 |
| Fusion A+B | 0.011 | 0.019 |

## Figures

![fig0_complex_machine-1-1](figures/fig0_complex_machine-1-1.png)

![fig1_detection_auprc](figures/fig1_detection_auprc.png)

![fig2_localization_hit100](figures/fig2_localization_hit100.png)

![fig3_topology_tests](figures/fig3_topology_tests.png)

![fig4_robustness](figures/fig4_robustness.png)

![fig5_per_event_localization](figures/fig5_per_event_localization.png)
