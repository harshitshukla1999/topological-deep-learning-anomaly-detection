# Topological Deep Learning for Anomaly Detection in Complex Networks

**Live results dashboard:** https://topological-deep-learning-anomaly-detection-hs.streamlit.app/

To run it locally: `streamlit run tdl_dashboard/app.py`

Harshit Shukla, M.Sc. Mathematics & Data Science, HBTU Kanpur.

Objective: a higher-order topology-aware and behaviour-sensitive framework for unsupervised
anomaly detection and sensor localization in multivariate sensor networks.

## Setup (VS Code, Windows / Mac / Linux)

1. Open this folder in VS Code (File > Open Folder).
2. Open a terminal (Terminal > New Terminal) and create a virtual environment:
   - Windows: `python -m venv .venv` then `.venv\Scripts\activate`
   - Mac/Linux: `python3 -m venv .venv` then `source .venv/bin/activate`
3. Install packages: `pip install -r requirements.txt`
4. The data is already included in `data/smd/` (machines 1-1, 1-2, 2-1, 3-1).
5. Run the checks, each should end with ALL CHECKS PASSED:
   - `python scripts/check_step1.py`
   - `python scripts/check_step2.py`
   - `python scripts/check_step3.py`
   - `python scripts/check_step4.py`
6. Run the baselines, then their checks:
   - `python experiments/e1_baselines.py` (writes only to `results/step5/`)
   - `python scripts/check_step5.py`
7. Day 2 checks:
   - `python scripts/check_step6.py`
   - `python scripts/check_step7.py`
   - `python scripts/check_step8.py`
   - `python scripts/check_step9.py`
   - `python experiments/e2_complex_selection.py` (writes only to `results/step10/`)
   - `python scripts/check_step10.py`
8. Day 3 checks:
   - `python scripts/check_step11.py` (about 3 minutes, trains once)
   - `python experiments/e3_branch_a.py` (about 25 minutes; writes only to `results/step12/`)
   - `python scripts/check_step12.py`
   - `python scripts/check_step13.py` (about 2-3 minutes, trains once)
   - `python experiments/e4_branch_b.py` (about 40 minutes; writes only to `results/step14/`)
   - `python scripts/check_step14.py`
   - `python scripts/check_step15.py` (Day 3 checkpoint; under 1 minute, trains nothing)
9. Day 4:
   - `python experiments/e5_fusion.py` (1-2 minutes, no training; writes only to `results/step16/`)
   - `python scripts/check_step16.py` (judges F1, F2)
   - `python experiments/e6_ablation_no_triangles.py` (about 40 minutes; writes only to `results/step17/`)
   - `python scripts/check_step17.py` (judges F3)
   - `python experiments/e7_rewiring_control.py` (about 40 minutes; writes only to `results/step18/`)
   - `python scripts/check_step18.py` (judges F4 and prints the full Day 4 verdict)
   - `python experiments/e8_official_baselines.py` (about 1 hour; writes only to `results/step19/`)
   - `python scripts/check_step19.py` (final comparison of every model)
   - `python experiments/e9_localization.py` (under 1 minute, no training; writes only to `results/step20/`)
   - `python scripts/check_step20.py`
   - `python experiments/e10_robustness.py` (about 20-30 minutes, no retraining; writes only to `results/step21/`)
   - `python scripts/check_step21.py`
10. Final results and audit:
   - `python experiments/e11_final_results.py` (about 1 minute; writes only to `results/step22/`)
   - `python scripts/check_step22.py`
   - `python scripts/check_all.py` (runs every check, steps 1 to 22, and prints one summary; about
     15-20 minutes. `--quick` skips the two checks that train a model, steps 11 and 13)

In VS Code, pick the `.venv` interpreter (Ctrl+Shift+P > "Python: Select Interpreter").

## Progress

| Step | File | Status |
| --- | --- | --- |
| 1. Load, clean, normalize | `src/data.py` | done |
| 2. Split and windows | `src/data.py` | done |
| 3. Interpretation labels | `src/labels.py` | done |
| 4. Metrics | `src/metrics.py` | done |
| 5. Isolation Forest, PCA | `src/baselines.py`, `experiments/e1_baselines.py` | done |
| 6. Sensor graph | `src/complex.py` | done |
| 7. Triangles | `src/complex.py` | done |
| 8. Boundary matrices, Hodge Laplacians | `src/complex.py` | done |
| 9. Edge signals | `src/complex.py` | done |
| 10. Choosing k, figure | `experiments/e2_complex_selection.py` | done |
| 11. Branch A model | `src/branch_a.py` | done |
| 12. Branch A results | `experiments/e3_branch_a.py` | done |
| 13. Branch B model | `src/branch_b.py` | done |
| 14. Branch B results | `experiments/e4_branch_b.py` | done |
| 15. Day 3 checkpoint | `src/criteria.py`, `scripts/check_step15.py` | done |
| 16. Fusion (Day 4) | `src/fusion.py`, `experiments/e5_fusion.py` | done |
| 17. Ablation: no triangles | `experiments/e6_ablation_no_triangles.py` | done |
| 18. Rewiring control | `src/rewiring.py`, `experiments/e7_rewiring_control.py` | done |
| 19. Official baselines (GDN, HLSAD) | `src/gdn.py`, `src/hlsad.py`, `experiments/e8_official_baselines.py` | done |
| 20. Localization analysis | `src/localization.py`, `experiments/e9_localization.py` | done |
| 21. Robustness | `src/robustness.py`, `experiments/e10_robustness.py` | done |
| 22. Final tables, figures and audit | `src/summary.py`, `experiments/e11_final_results.py`, `scripts/check_all.py` | done |
| 23. Report | - | next |

## Step 1 decisions

- Channels constant in training data are dropped (machine-1-1: 8 dropped, 30 sensors kept).
- Z-score uses training mean and std only.
- Std is floored at 0.01 (SMD is already scaled to [0, 1]); near-constant channels otherwise
  produced z-scores up to 68,000 on test.
- Z-scores are clipped to +/-20. Training data contains rare spikes (1 to 17 points per channel)
  that would otherwise create false correlations between sensors.

## Step 2 decisions

- Training period split in time order: first 80% = fit (model training), last 20% = validation
  (thresholds and fusion statistics). Never shuffled, so the future never leaks into training.
- Windows of 100 steps. Fit windows every 10 steps (machine-1-1: 2,270); validation and test
  windows every step, so every time step gets its own score.
- Each window scores at its LAST step. The first 99 test steps borrow the last 99 training steps
  as history (known past data), so all 28,479 test steps of machine-1-1 are scored.
- Windows are produced in batches on demand (`WindowSet.get`, `WindowSet.batches`), not stored:
  storing all test windows of machine-1-1 at once would need about 680 MB of RAM.

## Step 3 decisions

- `test_label` says WHEN anomalies happen (detection); `interpretation_label` says WHICH sensors
  were involved (localization). Each interpretation line is matched to the test_label segment it
  overlaps: 8, 10, 13 and 4 events for machines 1-1, 1-2, 2-1 and 3-1, one per segment.
- Sensor numbers in the interpretation file start at 1, so 1 is subtracted. Read as 1-based, only
  2 listed sensors on machine-1-1 are ones we dropped as constant; read as 0-based, 9 would be.
- Ranges are written with an exclusive end (`start-end`, end not included): this matches
  test_label exactly on 34 of 35 events. Exception: machine-1-1 event 0 (file ends at 16367,
  test_label at 16394); test_label is used for detection.
- Events listing at least half of the kept sensors are marked machine-wide (machine-1-1 event 1,
  machine-2-1 event 12, machine-3-1 event 3). Localization will be reported with and without them.
- Listed sensors that were dropped as constant (3 in total) cannot be ranked and are reported.

## Step 4 decisions

- Main detection metric: AUPRC. It needs no threshold and stays honest with rare anomalies.
  A random detector scores about the anomaly ratio (machine-1-1: 0.0946), so results are always
  compared against that baseline, not against 0.
- Also reported: ROC-AUC, and precision / recall / F1 at a threshold fixed on validation data
  (a high quantile of validation scores), never chosen with test labels.
- Point-adjusted F1 is reported only next to plain F1 and clearly labelled. On machine-1-1, a
  detector that flags a random 1% of steps gets plain F1 0.013 but point-adjusted F1 0.953.
- Localization: Precision@k and Recall@k (k = 1, 3, 5), and HitRate@100% / @150% as defined in
  the OmniAnomaly paper. A sensor's score is averaged over each event's segment, then ranked.
  Random rankings score at chance (HitRate@100% = 0.321 on machine-1-1), which is the floor.
- Every metric is tested on hand-worked examples with known answers (scripts/check_step4.py).

## Step 5 decisions and results

- Protocol for every model: fit on the fit split, threshold = 99th percentile of validation scores,
  score each test step once, then grade with test labels. Logged with threshold_source = validation_q0.99.
- Outputs go to `results/step5/` (runs.csv + scores/). Nothing outside that folder is written.
- `ref_oracle_best_f1_uses_test_labels` is a REFERENCE column only: best F1 over all thresholds,
  i.e. a threshold picked with test labels. It is computed by `reference_metrics()`, kept out of
  `detection_report()`, and never used as a result or to set a threshold.
- Both baselines beat random AUPRC on all four machines. PCA localizes clearly above chance on
  machines 1-1, 1-2 and 3-1; on machine-2-1 it is at chance (HitRate@100% 0.206 vs 0.205).
- The test period drifts from training (machine-3-1: some sensors ~1.8 std higher while labelled
  normal), so validation thresholds over-alert on test (PCA flags 29.9% of normal test steps on
  machine-1-1). AUPRC, which needs no threshold, is therefore the main metric.

## Step 6 decisions (Day 2 starts)

- Sensor graph built from the FIT split only (first 80% of training). Edge strength = absolute
  Pearson correlation; negative links count as relationships, their sign is kept.
- Union k-nearest-neighbours with k = 5: every sensor keeps its 5 most correlated partners,
  so no sensor is isolated. machine-1-1: 30 sensors, 122 edges, one connected part.
- Open point for step 10: the k-nearest rule forces weak edges for weakly related sensors
  (machine-1-2: 45 of 114 edges have |r| < 0.2). Step 10 decides between k-nearest only and
  k-nearest plus a minimum |r|, using edge stability between the two halves of the fit split.

## Step 7 decisions

- Triangles = every group of three sensors that are all joined (3-cliques), stored once as
  (i, j, k) with i < j < k plus the indices of their three edges. Cross-checked against NetworkX.
- Option A (k-nearest only, k = 5): 125 to 177 triangles per machine; 95 to 98% of edges lie in
  at least one triangle, so the higher-order structure is substantial.
- Weak edges (|r| < 0.2) appear in 43% of triangles on machine-1-2 and 39% on machine-2-1.
  Option B (k-nearest + |r| >= 0.2) removes them all and keeps 71 to 155 triangles, but leaves
  up to 5 sensors isolated. The A/B choice is made in step 10 with a training-only stability test.

## Step 8 decisions

- Orientation: edge i -> j and triangle i -> j -> k for i < j < k. B1 (N x E): -1 at the start
  sensor, +1 at the end. B2 (E x T): +1 on (i,j), -1 on (i,k), +1 on (j,k).
- L0 = B1 B1^T (graph Laplacian), L1_down = B1^T B1 (edges sharing a sensor),
  L1_up = B2 B2^T (edges sharing a triangle, the higher-order part), L1 = L1_down + L1_up.
- Verified against hand-worked matrices and theory: B1 B2 = 0; zero eigenvalues of L0 = connected
  parts (b0); zero eigenvalues of L1 = unfilled loops (b1); N - E + T = b0 - b1 + b2.
- - machine-1-1, option A: b0 = 1, b1 = 4, b2 = 11. The nonzero b2 comes from groups of four
  mutually joined sensors whose four triangles enclose an empty tetrahedron, because the
  complex stops at triangles. This does not affect L1, which uses only B1 and B2.
- Option B splits machines 1-1, 1-2 and 2-1 into 4 to 7 parts (isolated sensors count as parts).
- `scaled()` divides a Laplacian by its largest eigenvalue for numerically stable layers in Branch B.

## Step 9 decisions

- Each edge gets two signals per window: correlation (same either way) and lead-lag =
  (corr(x_i[t], x_j[t+1]) - corr(x_j[t], x_i[t+1])) / 2, positive when sensor i moves first.
  Lead-lag flips sign with the edge direction, so it is a true flow for the signed operators.
- Verified: a sensor copying another one step later gives lead-lag +0.46; identical sensors give
  correlation 1 and lead-lag 0; flat sensors give 0, not NaN; matches numpy on real windows;
  about 0.4 ms per window.
- Before any learning, edge correlations shift further from normal in anomalous windows on all four
  machines (machine-3-1: 0.228 vs 0.160).

## Step 10 decisions

- k chosen from the FIT split only: build the complex on each half of the fit split and measure
  edge overlap ABOVE CHANCE. Allowed: no isolated sensor, at least half of edges in a triangle.
- Chosen: k = 3, no minimum strength (DEFAULT_K = 3 in src/complex.py). Steps 6 to 8 now use it:
  machine-1-1 has 30 sensors, 74 edges, 52 triangles.
- Correction reported openly: the first version ranked by raw overlap and picked k = 8, the largest
  k tested. Raw overlap rises with density even between unrelated graphs (k = 8: 0.247 expected by
  chance). Above chance, k = 3 is the most stable on edges (+0.408) and triangles (+0.396).
  First-run files are kept in results/step10/original_rule_run/.
- Option B (minimum |r| = 0.2) is more stable but always leaves 3 to 5 sensors isolated, so it is
  excluded. Known limitation: weak edges remain (machine-1-2: 32% of edges have |r| < 0.2;
  23% of its triangles contain one, down from 43% at k = 5).
- Figures: results/step10/complex_<machine>.png.

## Step 11 decisions (Day 3 starts)

- Branch A = temporal GNN: sensor values -> graph mixing with A_hat = D^-1/2 (A + I) D^-1/2 of the
  k = 3 graph -> GRU over the last 50 steps -> graph mixing again -> predicted CHANGE from the last
  value. With its head switched off it equals the naive "repeat the last value" forecast.
- Two graph-mixing layers: a sensor's prediction depends only on sensors within 2 hops (checked).
- Training: fit split, windows every 10 steps, Adam (lr 1e-3), MSE, up to 20 epochs, early stopping
  on validation (patience 3). The GRU reads 50 of the 100 steps to keep training near 2 minutes.
- machine-1-1, seed 0: validation MSE 0.1845 vs naive 0.2283 (19% better); same seed = same result.

## Step 12 results (Branch A alone, 3 seeds)

- Scoring fixed beforehand: each sensor's error divided by its mean validation error; detection =
  mean over sensors; threshold = 99th percentile on validation; localization ranks sensors.
- Localization beats PCA on all four machines (Hit@100%: 0.819 vs 0.509, 0.695 vs 0.666,
  0.560 vs 0.206, 0.822 vs 0.617).
- Detection is above random everywhere but below the best Day 1 baseline on three machines
  (AUPRC 0.458, 0.153, 0.119, 0.272 vs 0.467, 0.333, 0.320, 0.679).
- machine-3-1: Branch A did not beat the naive forecast on validation (-4.0%), stopped after about
  7 epochs, and its seeds disagree (alerts 5% to 32%). Reported as a training weakness.

## Step 13 decisions

- Branch B = simplicial neural network on the edge signals of step 9. Layer (from the spec):
  H' = relu(H W0 + L1_down H W_down + L1_up H W_up) + H, three layers, scaled Laplacians (step 8).
- Task: hide about 15% of the edges and predict their [correlation, lead-lag] from the visible edges
  around them, with small input noise (denoising). Each edge also sees its own fit-split average
  ("usual value"); a hidden edge's current value is never seen, so it cannot copy itself.
- Scoring: edges split into 7 fixed groups; each group hidden once, so every edge is predicted once.
- Bar to beat: "predict each edge's usual value". machine-1-1: 0.0138 vs 0.0506 (72.8% better);
  machine-3-1 (where Branch A failed): 71.1% better.
- The triangle term learns: its weights moved more than the shared-sensor term's (11.7 vs 6.9).
- Fact for the viva: in a clique complex every pair of edges sharing a triangle also shares a sensor,
  so L1_up adds no new connections; it gives pairs inside filled triangles their own learned weights.
  Whether that helps is tested by switching it off (use_up=False) in the ablation.
- Max epochs raised from 30 to 60 because validation error was still falling at 30 (decided on
  validation only, before any test score). About 1.3 s per epoch, about 80 s per run.

## Step 14 results (Branch B alone, 3 seeds)

Official numbers from the laptop run (20 Nov 2026); a second run elsewhere differed only slightly
(some seeds stopped at a different epoch), with the same conclusions.

- Run: `python experiments/e4_branch_b.py` (about 40 minutes on the laptop), then
  `python scripts/check_step14.py`. Writes only to results/step14/.
- Scoring fixed beforehand: each edge's error (predicted while hidden) divided by its mean
  validation error; detection = mean over edges; threshold = 99th percentile on validation;
  a sensor's localization score = mean score of the edges touching it.
- Learning works on every machine and seed: 42% to 73% lower validation error than
  "predict each edge's usual value" (machine means 68.2%, 55.1%, 52.0%, 67.1%).
- Detection is above random everywhere (AUPRC 0.310, 0.100, 0.193, 0.178). It beats Branch A and
  PCA on machine-2-1 (0.193 vs 0.119 and 0.149), and is below the best Day 1 baseline on all four.
- Localization is above chance everywhere (Hit@100% 0.603, 0.422, 0.387, 0.372). It beats PCA on
  machine-1-1 and machine-2-1, but is below Branch A on all four machines.
- machine-3-1: ROC-AUC is high (0.95 to 0.96) but the validation threshold over-alerts (10% to 18%
  of test steps), the same test-period drift seen on Day 1.
- 9 of 12 runs used all 60 epochs. Any change to that is decided on validation only, in a new folder.
- Takeaway: Branch B is a weaker standalone detector than Branch A. Whether it adds anything when
  combined with Branch A is tested in fusion (Day 4), against criteria declared in step 15.

## Step 15: Day 3 checkpoint (criteria declared before fusion)

- All rules live in `src/criteria.py`, written before any fused score exists. The file is frozen:
  criteria.py SHA-256: `4b9c3367527fc88291ff253e8be1275e682082849fee5b78f4a9684a578da88e`
  (line endings normalised). `scripts/check_step15.py` and every later step check this value; any
  later change must be reported as a deviation.
- Day 3 gates, judged from steps 5, 12 and 14 and from VALIDATION scores only. All must pass to go on
  to fusion; otherwise the project switches to the fallback.
  - D1 protocol: 12 runs per branch, every threshold from validation q0.99.
  - D2 both branches detect above random on all 4 machines.
  - D3 Branch B beats "predict the usual value" on validation, every machine and seed.
  - D4 Branch B is not a copy of Branch A: Spearman correlation of their validation scores < 0.90
    on at least 3 of 4 machines (if it were a copy, fusion could not help).
  - D5 at least one branch localizes above chance + 0.05 on all 4 machines.
- Fusion rule (fixed now, no weights tuned on test): each branch's step score is scaled by its own
  validation median and IQR; fused score = mean of the two; threshold = 99th percentile of fused
  validation scores. Fused sensor score = mean of the two branches' sensor scores (both already
  have mean 1 per sensor on validation). Seed s of A is paired with seed s of B.
- Day 4 success criteria (test data, mean of 3 seeds, each must hold on at least 3 of 4 machines):
  - F1 fused AUPRC >= max(Branch A, Branch B).
  - F2 fused Hit@100% >= Branch A Hit@100% - 0.02.
  - F3 triangles matter: fusion with full Branch B beats fusion with Branch B without L1_up (use_up=False).
  - F4 real structure matters: fusion with Branch B on the real complex beats fusion with Branch B on a
    degree-preserving rewired complex.
- Allowed claims: "higher-order topology adds measurable value" only if F1, F3 and F4 all hold.
  F1 alone allows only "combining relation-level and sensor-level scores helps". Results are always
  shown next to Isolation Forest and PCA (and GDN / HLSAD when available); beating them is reported
  honestly either way but is not a gate.
- Fallback (if a Day 3 gate fails, or F1 and F3 both fail): Hodge-spectral features + Isolation Forest.
  Edge signals are split by the Hodge decomposition of L1 into gradient, curl and harmonic parts;
  their energies are scored under the same protocol. The negative result is reported, not hidden.

## Step 16: fusion (Day 4 starts)

- `experiments/e5_fusion.py` applies the frozen rule of step 15 to the SAVED scores of steps 12 and 14:
  no training, no new setting. It refuses to run if `src/criteria.py` no longer matches its declared
  fingerprint. Writes only to results/step16/.
- Shared code in `src/fusion.py` (loading branch scores, fusing, grading), so steps 16 to 18 fuse in
  exactly the same way.
- `scripts/check_step16.py` keeps two kinds of output apart: [PASS]/[FAIL] integrity checks (fusion
  built as declared, reproducible, threshold from fused validation scores only) and the verdicts on
  criteria F1 and F2 (HOLDS / DOES NOT HOLD), which are results and are reported either way.
- Official results (laptop, 21 Nov 2026, mean of 3 seeds):

  | machine | AUPRC A | AUPRC B | AUPRC fused | best Day 1 | Hit A | Hit fused |
  | --- | --- | --- | --- | --- | --- | --- |
  | machine-1-1 | 0.458 | 0.310 | 0.490 | 0.467 | 0.819 | 0.816 |
  | machine-1-2 | 0.153 | 0.100 | 0.156 | 0.333 | 0.695 | 0.693 |
  | machine-2-1 | 0.119 | 0.193 | 0.193 | 0.320 | 0.560 | 0.566 |
  | machine-3-1 | 0.272 | 0.178 | 0.316 | 0.679 | 0.822 | 0.738 |

- F1 HOLDS (3 of 4): fusion beats both branches on machines 1-1, 1-2 and 3-1; on machine-2-1 it
  equals Branch B to three decimals and misses by less than 0.001.
- F2 HOLDS (3 of 4): fused localization stays within 0.02 of Branch A except on machine-3-1
  (0.738 vs 0.822).
- Reported, not gated: fusion beats the best Day 1 baseline on 1 of 4 machines (machine-1-1).
- Alerts at the validation threshold: 8.2%, 2.3%, 1.4%, 25.4% (machine-3-1 drift, as before).
- Observation: on anomalous steps Branch A's sensor scores are 10 to 20 times larger than Branch B's,
  so the declared mean of sensor scores is largely decided by Branch A. This is a property of the
  frozen rule, reported here; any change would be a declared deviation (e.g. in the major project).

## Step 17: ablation - Branch B without triangles

- `experiments/e6_ablation_no_triangles.py` retrains Branch B with one switch changed: `use_up=False`,
  so the layers drop the L1_up term and edges interact only through shared sensors. Same complex,
  signals, seeds, hidden-edge groups, epochs and scoring as step 14. Each ablated model is scored
  alone and fused with Branch A by the same frozen rule. Writes only to results/step17/.
- `scripts/check_step17.py` confirms the ablated model ignores triangles (scrambling L1_up changes no
  prediction), that the hidden-edge groups equal step 14's, and judges criterion F3: fusion with the
  full Branch B must beat fusion with the ablated one in AUPRC on at least 3 of 4 machines.
- If F3 does not hold, the report may not claim that the triangles themselves add value (step 15).
- Official results (laptop, 21 Nov 2026, mean of 3 seeds):

  | machine | val error full | val error no triangles | AUPRC fused full | AUPRC fused no triangles |
  | --- | --- | --- | --- | --- |
  | machine-1-1 | 0.0161 | 0.0294 | 0.490 | 0.494 |
  | machine-1-2 | 0.0199 | 0.0284 | 0.156 | 0.164 |
  | machine-2-1 | 0.0154 | 0.0222 | 0.193 | 0.202 |
  | machine-3-1 | 0.0140 | 0.0251 | 0.316 | 0.347 |

- F3 DOES NOT HOLD (0 of 4): fusion without the triangle term is slightly better on every machine.
- Yet the triangle term lowers Branch B's validation prediction error on all 4 machines (by 30% to
  45%): triangles help Branch B MODEL the sensor relations, but this does not turn into better
  detection. A possible explanation (a hypothesis, not tested here): a model that reconstructs
  relations better also reconstructs anomalous relations better, shrinking the errors used as scores.
- Consequence (step 15 rules): no fallback, because F1 holds; but the report may not claim that the
  triangles add value to detection, and must state this negative result.



## Step 18: rewiring control

- Question: does Branch B need the REAL sensor relations, or would any graph of the same shape do?
- `src/rewiring.py` rewires the real k = 3 sensor graph by degree-preserving double-edge swaps
  (10 x E swaps; connected graphs stay connected): every sensor keeps its number of neighbours and
  the number of edges is unchanged, but only 16% to 29% of the real pairs survive. Rewiring seed =
  model seed, so 3 different random graphs per machine.
- Caveat, reported openly: random graphs close far fewer triangles (10 to 23 instead of 41 to 52), so
  F4 compares real structure against random structure with fewer triangles. Step 17 already showed
  that triangles alone do not improve detection, which limits this confound.
- `experiments/e7_rewiring_control.py` retrains Branch B (with L1_up) on each rewired complex, scores
  it alone and fused with Branch A by the frozen rule. Writes only to results/step18/ (runs, history,
  scores, models, and graphs.csv with every rewired edge list).
- `scripts/check_step18.py` confirms degrees are preserved, the pairing really changed, each graph is
  rebuilt exactly from its seed, and re-scoring reproduces the logged AUPRC; then judges F4 and prints
  the full Day 4 verdict (F1 to F4) with the claims allowed by step 15.
- Official results (laptop, 21 Nov 2026, mean of 3 seeds):

  | machine | gain vs usual, real | gain vs usual, rewired | AUPRC fused, real | AUPRC fused, rewired |
  | --- | --- | --- | --- | --- |
  | machine-1-1 | 68.2% | 57.6% | 0.490 | 0.488 |
  | machine-1-2 | 55.1% | 17.1% | 0.156 | 0.173 |
  | machine-2-1 | 52.0% | 18.7% | 0.193 | 0.225 |
  | machine-3-1 | 67.1% | 43.4% | 0.316 | 0.332 |

- F4 DOES NOT HOLD (1 of 4): fusion with Branch B on random pairs is as good or better on 3 machines;
  Branch B alone also scores higher on random pairs on 3 of 4 machines.
- Yet real sensor relations are far more learnable: Branch B beats "predict the usual value" by
  52% to 68% on the real graphs but only 17% to 58% on random ones.
- Possible reading (a hypothesis): what helps detection is that relations between sensors change during
  anomalies in general, not which particular pairs are watched.
- Full Day 4 verdict (check_step18.py): F1 HOLDS, F2 HOLDS, F3 and F4 DO NOT HOLD. Allowed claims:
  combining relation-level and sensor-level scores helps; fusion keeps Branch A's localization. The
  report may not claim that triangles or the real sensor structure improve detection.

## Step 19: official baselines (GDN and HLSAD)

- Two published methods, run under exactly this project's protocol (fit / validation / test, threshold
  = 99th percentile of validation scores, test labels only for grading). Reported, not gated (step 15).
- GDN, Graph Deviation Network (Deng and Hooi, AAAI 2021), `src/gdn.py`: a dense re-implementation of
  the authors' public code (github.com/d-ailin/GDN) without torch_geometric; settings from their
  run.sh: window 5, embedding 64, top-k 5 (the list includes the sensor itself, so 4 others + itself),
  batch 32, up to 30 epochs, Adam 1e-3, early stopping on validation loss with patience 15, dropout 0.2.
  Scoring as in their evaluate.py: |error| normalised by median and IQR (+0.01), mean over the current
  and 3 previous steps, max over sensors; sensors ranked by their normalised deviation.
- HLSAD, Hodge Laplacian-based Simplicial Anomaly Detection (Frantzen and Schaub, KDD 2025),
  `src/hlsad.py`: the published method closest to this project's idea. Per snapshot: Hodge Laplacian
  spectra (L0, L1 down, L1 up, L2 down; top 10 each = 40 values, l2-normalised); score = 1 - |cosine|
  between the current spectrum and the leading left singular vector of the previous 5 (short) and 10
  (long) spectra, maximum of the two. No training, deterministic: one run per machine.
- Declared deviations and choices (the papers leave them open or they would break the protocol):
  - GDN: median and IQR come from VALIDATION errors (the official code uses test errors); threshold
    from validation (the official code reports the best F1 over thresholds, which uses test labels);
    the first 3 test steps are smoothed over the steps available (the official code sets them to 0);
    input = this project's preprocessing, like every model.
  - HLSAD: the paper does not say how to build complexes from sensor series. Snapshot at step t = the
    100-step window ending at t; edges = pairs with |correlation| >= theta; theta set on the FIT split so
    snapshots are on average as dense as the k = 3 graph; clique lifting to triangles; this project's
    signed boundary matrices; context snapshots one full window apart (t - 100, t - 200, ...), because
    consecutive windows overlap by 99%. HLSAD scores the whole complex, so it gives no sensor ranking.
- `scripts/check_step19.py` verifies the GDN graph rule, validation-only normalisation, the smoothing
  rule and reproducibility; HLSAD's theta (from the fit split), density, normalisation, determinism and
  score range; then prints the comparison of every model in the project.
- Official results (laptop, 27 Nov 2026; mean over seeds):

  | model | AUPRC 1-1 | 1-2 | 2-1 | 3-1 | mean | Hit@100% mean |
  | --- | --- | --- | --- | --- | --- | --- |
  | Isolation Forest | 0.356 | 0.333 | 0.320 | 0.305 | 0.328 | - |
  | PCA | 0.467 | 0.212 | 0.149 | 0.679 | 0.377 | 0.499 |
  | GDN (AAAI 2021) | 0.746 | 0.161 | 0.202 | 0.522 | 0.408 | 0.584 |
  | HLSAD (KDD 2025) | 0.072 | 0.018 | 0.045 | 0.007 | 0.035 | - |
  | Branch A | 0.458 | 0.153 | 0.119 | 0.272 | 0.250 | 0.724 |
  | Branch B | 0.310 | 0.100 | 0.193 | 0.178 | 0.195 | 0.446 |
  | Fusion A+B | 0.490 | 0.156 | 0.193 | 0.316 | 0.289 | 0.703 |

- Detection: GDN has the best mean AUPRC; the best model per machine is GDN (1-1), Isolation Forest
  (1-2, 2-1) and PCA (3-1). The fusion beats GDN on none of the 4 machines. GDN flags about 50% of test
  steps on machine-1-1 at the validation threshold (test-period drift, as for the other models).
- Localization: Branch A is best on every machine and beats GDN on all 4 (by 0.10 to 0.17); the
  fusion also beats GDN on all 4. This is the project's main positive result.
- HLSAD scores below random on SMD (ROC-AUC 0.28 to 0.43). The implementation passes a known-answer
  test (it flags a synthetic change of correlation structure), so this reflects the data and our
  lifting choice: SMD anomalies are mostly value deviations, not changes of correlation structure.



## Step 20: localization analysis (event by event)

- Question: Branch A localizes best on average (step 19). Does that hold event by event, or does it
  come from a few events?
- `src/localization.py` computes the step 4 metrics per event from the SAVED sensor scores of PCA,
  GDN, Branch A, Branch B and the fusion; `experiments/e9_localization.py` writes per-event results
  (events.csv), paired comparisons (comparisons.csv: wins / ties / losses, mean difference, 95% bootstrap
  CI over events, Wilcoxon signed-rank p) and a per-event figure (per_event_hits.png). No training.
- Status, stated plainly: descriptive and post-hoc. The models and their averages were known before this
  analysis was written, and events on the same machine are not independent, so p-values are indicative.
- `scripts/check_step20.py` confirms the per-event values are the same metric as before: averaged per
  machine and seed they reproduce every logged Hit@100% of steps 5, 12, 14, 16 and 19.
- Official results (laptop, 27 Nov 2026), Hit@100% per event, 35 events (chance 0.242):
  Branch A 0.688, Fusion 0.679, GDN 0.543, PCA 0.454, Branch B 0.445.

  | comparison (all 35 events) | better / equal / worse | mean difference [95% CI] |
  | --- | --- | --- |
  | Branch A vs GDN | 24 / 5 / 6 | +0.145 [+0.080, +0.215] |
  | Fusion vs GDN | 23 / 6 / 6 | +0.136 [+0.069, +0.207] |
  | Branch A vs PCA | 24 / 6 / 5 | +0.234 [+0.131, +0.339] |
  | GDN vs PCA | 23 / 1 / 11 | +0.089 [-0.016, +0.191] |

- Branch A's localization advantage over GDN is broad: 24 of 35 events, the same without the 3
  machine-wide events (22 / 5 / 5, +0.154), and at every event size (1-3, 4-8, 9+ sensors).
- GDN's own advantage over PCA is not clear event by event (its interval includes 0).
- Complementarity left unused: on some events where Branch A fails completely (machine-2-1 events 0, 8,
  9, 11), Branch B or GDN does better (event 11: B 0.467), but the fusion also scores 0 there, because
  Branch A dominates the averaged sensor scores. A fusion that uses both would be a natural next step.


## Step 21: robustness (noisy and missing test data)

- Question: how do the trained models behave when the TEST data is degraded? Declared before running
  (src/robustness.py): Gaussian noise 0.25 and 0.5 (z-score units), and 10% or 25% of sensors dead for
  the whole test period (imputed at their training mean). Thresholds and normalisation stay those of the
  CLEAN validation data, as in deployment. Seed 0 of each model, re-scored from its saved weights; nothing
  is retrained. One fixed random draw per machine and condition, shared by all models.
- `experiments/e10_robustness.py` scores Branch A, Branch B, the fusion (frozen rule), GDN and PCA under
  each condition. Writes only to results/step21/.
- `scripts/check_step21.py` confirms the perturbations are exactly as declared, and that re-scoring the
  CLEAN test data through the same code reproduces every model's saved scores (so the degraded results
  come from the same models); then prints clean vs degraded results, whether Branch A's localization lead
  over GDN survives, and each model's stability across seeds.
- Official results (laptop, 28 Nov 2026), seed 0, mean over 4 machines; share of clean performance kept:

  | model | AUPRC clean | noise 0.25 | noise 0.5 | missing 10% | missing 25% | Hit@100% clean | worst Hit kept |
  | --- | --- | --- | --- | --- | --- | --- | --- |
  | Branch A | 0.246 | 91% | 74% | 99% | 101% | 0.726 | 87% |
  | Branch B | 0.201 | 18% | 17% | 79% | 55% | 0.428 | 49% |
  | Fusion A+B | 0.279 | 26% | 23% | 93% | 78% | 0.697 | 52% |
  | GDN | 0.373 | 95% | 73% | 88% | 99% | 0.599 | 88% |
  | PCA | 0.377 | 99% | 97% | 95% | 99% | 0.499 | 100% |

- Branch A's localization lead over GDN survives degraded data: 4 of 4 machines under both noise levels
  and 10% missing sensors, 3 of 4 with 25% missing.
- Branch B, and through it the fusion, is fragile: under noise its detection falls below random, and dead
  sensors make it flag almost every step. Its edge signals are correlations, and many SMD sensors are
  flat for long periods: noise turns them into random signals, and a dead sensor breaks every relation
  it belongs to. The fusion's clean-data gain (F1) therefore comes with a robustness cost.
- Stability across 3 seeds (std, mean over machines): Branch A 0.010 AUPRC / 0.029 Hit@100%;
  GDN 0.042 / 0.063 - Branch A is 2 to 4 times more consistent.


## Step 22: final tables, figures and audit

- `experiments/e11_final_results.py` builds every table and figure of the report from the logged
  results/*/runs.csv files only (and the dataset table from the data). Nothing is typed by hand and
  nothing is retrained. Writes only to results/step22/: 12 tables (CSV and Markdown), 5 figures, and
  RESULTS.md, which holds all of them plus the claims allowed by the step 15 rules.
- Figures use one fixed, colour-blind-checked palette (every model keeps its colour in every figure);
  every figure has a matching table, as the palette's contrast check requires.
- `scripts/check_step22.py` recomputes the main tables and the F1-F4 verdicts with code independent of
  `src/summary.py`, and confirms RESULTS.md is newer than every results file.
- `scripts/check_all.py` is the final audit: it runs all check scripts in order and prints one summary.
