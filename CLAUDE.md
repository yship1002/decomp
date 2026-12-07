# EDUnits_nocp: NN surrogate -> certification -> overall lower bound

State as of 2026-12-04, written from the code and the 2026-12-03 snapshot README. Run everything from the repo root.

## Pipeline

Scenario `s` = 1, 2, 3.

### 1. Data: `sample_points_ED.py <s>` (cluster: `sample_points_ED.sbatch`)
- BARON, 30 s per point, feasibility tolerance 1e-6, seed 42; 100000 kept points, the SAME flowsheet points for all three scenarios (record k = same point).
- Since 2026-12-07: flowsheet sampling on the 5 free variables left by the first-stage constraints and the unit balances: N7 fixed by the 500 t target, N2 = N_feed - N7, W2 = W_feed - W7, stream 3 = 7 + 6, stream 5 = 7 + 8. W7 uniform on the interval the stream-7 purity/cap constraints allow (3.017-4.065); recycles N6, W6, N8, W8 log-uniform in their original variable bounds. A draw is kept only if all 16 y are inside their bounds and every first-stage constraint holds (about 17% kept). The user's global optimum is reachable exactly.
- Each scenario fixes its unit's 4 outlets from the point; min f_s over scenario-s unit constraints only (first-stage constraints off). Timeouts are labelled infeasible.
- Output: `EDUnit_S<s>.jsonl` (and `.progress`); copy to `data/OMLT/`. The old design (15000-250000 L/d, 1366-15000 mg/L, rec 0.03-0.95, cf 1.05-30) is in `data/OMLT/EDUnits_nocp_<s>_pts_ED_tol1e-6.jsonl`; it misses the global optimum for units 2 and 3.
- `OUT_DIR`, `BARON_EXE`, `BARON_LIC` in the script are cluster paths; edit them on another machine.
- Feasibility-classifier pipeline on this data: `train_feas_classifier.py <s>` (base anaconda), `certify_feas_classifier.py <s> <time_s>` (max g_s over first-stage + scenario-s constraints, no sampling range) and `solve_s1_with_nn23.py [A|C] <time_s>` (pyomo env, Gurobi).

### 2. Train (Python with torch; base anaconda on the original Mac)

    CAP_PCT=90 W_OVER=200 python train_torch_samplein_mixedall.py <s>

- Both env vars are required (script defaults are 100 and 20).
- Raw inputs nInN, nInH2O, rec, cf -> ln(cost). ReLU [32,32,16].
- Asymmetric Huber (over-prediction x200), Adam, cosine LR from 1e-2, batch 32, 500 epochs, best-validation checkpoint, seed 0.
- Infeasible/timeout points get labels interpolated from the 10 nearest feasible points (weighted toward cheaper), are merged with feasible points, then capped at the 90th percentile of feasible labels. `out_of_bound` points are excluded.
- Output: `nn_pts_ED/EDUnits_nocp_<s>_log_32x32x16relu_rawin_SAMPLEIN_asymhuber_w200_cap90_mixedall.{npz,json}`

### 3. Certify (Python with pyomo, omlt, onnx, gurobipy; run all three scenarios)

    python certify_sampled.py <s> <time_limit_s> asymhuber_w200_cap90_mixedall

- Pass the tag: the script's default lacks `_mixedall`.
- delta_s = min f_s - exp(NN_s) over first-stage + scenario-s constraints of `NSPLIB/src/instances/EDUnits_nocp/EDUnits_nocp.py`.
- Sample-to-stream link: N_c = rec*nInN, W_c*cf = rec*nInH2O, dilute = inlet - concentrate.
- (concentrate, dilute) streams: s1 (3, 2), s2 (5, 6), s3 (7, 8).
- NN embedded with OMLT `ReluBigMFormulation`; solved with Gurobi (`gurobi_direct_minlp`, NonConvex=2).

### 4. Overall problem

    python solve_overall_sampled.py <time_limit_s> asymhuber_w200_cap90_mixedall

- min sum_s exp(NN_s) over first-stage constraints only; inlet streams (1, 4, 5) are also linked.
- LBD = solver lower bound + sum of the certified `delta_lb` from step 3.

The inlet conc of every unit is limited to the sampled range 1366-15000 mg-N/L, and the bounds hold only for designs inside it.

## Results (2026-12-03)

Full table: `nn_pts_ED/saved_2026-12-03_mixedall/README.md` (that folder also has the `.onnx` networks).

| s | delta valid LB | delta best found | status |
|---|---|---|---|
| 1 | -29446 | -29446 | optimal |
| 2 | -161024 | -33067 | 60 s limit |
| 3 | +5823 | +5823 | optimal |

- Overall sum exp(NN) = 61083. LBD = -123565 with these deltas; -103149 using S2's earlier valid -140608 (from an earlier run without the conc limit, so also valid here; that run's script was removed).
- Scenario 2 is the bottleneck (worst point at the corner: max N, max water, rec 0.95, cf 1.05).

## Next ideas (not yet tried)
Reduce over-estimation: standardized inputs; squared + worst-case penalty on over-prediction; post-hoc output shift; train without interpolated infeasible labels.

## Notes
- The usage text inside some scripts is out of date (e.g. mentions `export_onnx.py`, which was removed; it wrote Sigmoid activations and was wrong for these ReLU nets).
