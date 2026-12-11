# DecompConv — context

Decomposition-based global optimization for two-stage stochastic nonconvex NLP/MINLP
(reduced-space B&B on first-stage y; Cao & Zavala CZ bound, Li & Grossmann Lagrangean
(LG) + Benders cuts). Problem instances live in `NSPLIB/`. See `README.md`.

Python env: `~/anaconda3/envs/pyomo/bin/python`.

## Branch `ADMM` — ADMM multipliers for the Lagrangean lower bound

Goal: test whether ADMM (Multiplier_Notes.pdf, ADMM_implementation_spec.md) gives
better Lagrangean multipliers / cuts than the subgradient method, at the ROOT node only
(no full B&B yet).

### Code
- `src/models/admm_method.py` — `ADMMMethod`. ADMM from ybar0 = box midpoint, lam0 = 0:
  `y_w+ = argmin f_w + lam_w^T(y-ybar) + rho/2||y-ybar||^2`, `ybar = mean(y_w+)`,
  `lam_w += rho(y_w+ - ybar)` then re-centred so sum_w lam_w = 0.
  - `cut_type='plain'`: every visited lam (lam_0..lam_K) evaluated in the plain LG
    subproblems -> linear Benders cuts (same attributes as `SubgradientMethod`).
  - `cut_type='vu'`: every penalized solve gives the notes' concave cut
    `eta_w >= Lb - lam^T(y-ybar) - rho/2||y-ybar||^2` (no plain solves).
- `src/models/lagrangean_model.py` — `calc_lbd(..., multiplier_source=)`:
  `'subgradient'` (default), `'admm'` (kwargs `admm_iter`, `admm_rho`), `'admm_vu'`.
  `LagrangeanModel.add_vu_cuts`. The old `aug_lag` branch was removed.
  `_init_sm(stepsize_rule='colortv'|'colortv_paper', colortv_beta0/cg/cy/cr)`.
- `src/models/stepsize_rules.py` — `ColorTVPaperRule`: ColorTV as in Frangioni,
  Gendron & Gorgone (2017), nu = beta (f_lev - L)/||d||^2, f_lev = `ubd_provided`,
  beta0 = 1.5, c_g = 1, c_y = c_r = 50 (Table A.1). The old rule (beta used directly as
  the step, beta0 = 1e-5) is still the default.
- `src/models/subgradient_method.py` — passes d_{i-1} to the paper rule.
- `src/utility/solvers.py` (BARON) — kwargs `baron_maxtime`, `baron_epsr`, `baron_epsa`,
  `baron_feastol`; repair of BARON's out-of-bounds point when the incumbent is found in
  preprocessing (re-solve with `LBTTDo=0`, `baron_repair=True` by default).

### Experiment
`admm_lg_root_compare.py <process|ex844> [arm|all|report]` — 20 scenarios, root node,
6 cuts per scenario per arm, same Benders master, BARON MaxTime 60,
EpsR = EpsA = AbsConFeasTol = 1e-6, K = 5, rho = 10. Arms: `subgrad_old`,
`subgrad_paper`, `admm_plain`, `admm_vu`. The script writes
`results/LG/admm_lg_root_compare_<inst>20_<arm>.json` (not committed; rerun to regenerate).
The numbers below are from the 2026-12-10 runs.

| instance (ref UBD)   | arm           | Benders LB | best single LG | solves | wall s |
|----------------------|---------------|-----------:|---------------:|-------:|-------:|
| process (-4422.39)   | subgrad_old   |   -11937.4 |       -15888.9 |    120 |   17.5 |
|                      | subgrad_paper |   -10246.9 |       -14313.0 |    120 |   20.1 |
|                      | admm_plain    |   -10145.6 |       -11406.8 |    220 |   26.6 |
|                      | admm_vu       |   -6.598e9 |       -6.598e9 |    120 |   19.6 |
| ex844 (748.34)       | subgrad_old   |      605.9 |          605.9 |    120 |   18.1 |
|                      | subgrad_paper |      709.2 |          709.1 |    120 |   18.9 |
|                      | admm_plain    |      647.9 |          647.9 |    220 | 2943.8 |

Findings so far:
- process: ADMM-plain slightly beats paper-ColorTV subgradient on the Benders LB, but
  ybar barely moves (rho = 10 is unscaled vs x2 in [0, 16000]); penalized solves cost
  ~16x the BARON CPU of plain ones.
- ex844: paper-ColorTV subgradient is best; ADMM is far slower (penalized solves hard).
- admm_vu is useless at the root: the (S rho/2) D2 term ~ 6.6e9 dominates.

### Open ideas / next steps
- Scale rho per y component (e.g. by box width) so ybar actually moves.
- Try ADMM in the full B&B (smaller boxes make the V^u cut less loose).
