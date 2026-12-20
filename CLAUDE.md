# DecompConv — context

Decomposition-based global optimization for two-stage stochastic nonconvex NLP/MINLP.
Problem instances live in `NSPLIB/`. See `README.md`.

Python env: `~/anaconda3/envs/pyomo/bin/python` (no SciPy; gurobipy and BARON available).

## Branch `LLM` — custom decomposition for `EDUnits_nocp` (last worked 2026-12-18)

### Goal and working rules (from the user)
- Have the LLM find cuts / strategies for `EDUnits_nocp`.
- **Wants a decomposition method, not a direct solve**: real plants have many units.
  Relaxing the linking constraints gives a bad LBD, so it needs custom cuts.
- Use BARON only to certify, as little as possible.
- Change any code without asking; **never commit**.
- Explain in plain words; the user checks the reasoning step by step.

### Problem
Three ED units with recycle. y = N and W molar flows of streams 1..8 (16 vars).
Unit 1: in 1, conc 3, dil 2. Unit 2: in 4, conc 5, dil 6. Unit 3: in 5, conc 7, dil 8.
Scenario = unit. Stored UBD was 57608.7 (`results/CZ/EDUnit_nocp.py`).
Earlier Benders / ADMM root bounds (other branch `ADMM`) were about 2,200.

### Files of this branch (uncommitted until the user commits)
- `NSPLIB/src/instances/EDUnits_nocp/EDUnits_nocp.py`:
  - **`flowSplit` lower bound 0 -> 0.1** (unit 3 init 0.1). This changes the model for every
    user of the instance; the cluster experiment needs it.
  - `const_model(add_balances=False, tighten=False)`. `add_balances` adds each unit's N and W
    balance to the first-stage constraints (6 dof left). `tighten` shrinks y boxes by Gurobi
    LPs (`gurobipy` imported only inside `_tighten_bounds`, so the default model and the
    cluster run do not need Gurobi). Both off = same as before apart from `flowSplit`.
- `NSPLIB/src/main.py`: `sp.source_model = pm` (keeps Params alive; `run_cz_adapt.py` reads
  the feed data from `sto.source_model`).
- `NSPLIB/src/instances/EDUnits_nocp_rcf6/EDUnits_nocp_rcf6.py`: the whole problem definition
  for the experiment (merged from the old `EDUnits_nocp_rcf` + `cz_rcf6.py` + constants of
  `edunits_reduced.py`, all deleted). First stage = 6 variables rec1..3, cf1..3 (the mixer
  balances are solved in closed form). Contains `const_model`, `feed_and_root`,
  `scenario_model(s, box, feed, hs)` (unit s with all its equations; `hs` = salt-price term
  h_s = (g1+g2+g3)/3 - g_s), `UBD = 85139.2`. Checked equal to the pre-merge versions
  (variables, bounds, constraints, objective).
- `hs_fit.py`, `run_cz_adapt.py`, `cz_adapt.sbatch`: the adaptive h_s experiment, see below.
- Deleted on 2026-12-18 at the user's request: `run_cz_rcf6.py`, `run_full_rcf6.py`,
  `cz_rcf6.sbatch`, `full_rcf6.sbatch`, the cluster logs and `results/h_s_note/` (notes on the
  physics h_s). Their numbers are kept in the next section. Restore the four scripts with git.

### Earlier cluster runs (2026-12-15; scripts above deleted, numbers kept)
CZ branch and bound on `EDUnits_nocp_rcf6`, 6 first-stage variables (rec1..3, cf1..3), UBD 85139.2
given, BARON 600 s per subproblem, 6.5 h of nodes. Full-space BARON solves the model in 4.9 s
(optimum 85139.47), so decomposition is not faster here.
- plain objective: root LBD 3,755; final LBD 62,585 (gap 26.5%); 937 nodes.
- physics h_s (salt-price term, h_s = (g1+g2+g3)/3 - g_s, g_t = minimum price of moving the salt of
  unit t, from unit physics): root LBD 21,896; final 76,523 (gap 10.1%); 155 nodes.
- Neither reached the 1% tolerance. Open: UBD 85139.2 differs from the 56848.1 below, probably
  flowSplit >= 0.1 and the model change; not checked.

### Adaptive h_s experiment (set up 2026-12-17/18; the cluster run is not submitted yet)
**Question:** can the added term be learned from data alone, with no unit knowledge (alpha = 0)?
The user wants a method that works on general problems, so no `g_t` of unit physics is used.
**Idea.** Scenario s solves `min cost_s + (1/3) sum_t h_t - h_s` on the node box. The added terms sum
to zero for any h, so the sum of the three BARON lower bounds is a valid node bound for any weights.
`h_s(y) = 1e4 * sum_i (beta_si u_i + gamma_si u_i^2)`, u = y scaled to [0,1] on the ROOT box
(12 weights per unit). Weights 0 = plain Cao & Zavala. The constraint sum_s theta_s = 0 only removes a
redundancy (adding one function to every h_s changes nothing).
**One round** = solve the 3 scenario subproblems globally (BARON), store a point (y, cost of unit s
alone, without the added term) per scenario in a pool shared by all nodes, then refit the weights by
an LP: max sum tau_s subject to tau_s <= f_k + a_s(y_k; theta) for every stored point inside the node box,
weights within +-delta of the best weights so far (|weight| <= 20), a_s = mean h - h_s. The LP is linear
in the weights because y_k are numbers. Its optimum is an optimistic guess, not a bound (it can exceed
the true optimum). delta starts at 1, doubles (max 8) after an improving round, halves (min 0.05) otherwise.
**One node** = 5 rounds. Root round 1 uses weights 0; a child starts from its parent's best weights.
Node bound = max(best round total, parent's bound). The per-scenario bound inheritance of
`cz_model.py:193` is NOT used (weights differ between nodes). If a scenario has no stored point in the
box, the node stops refitting; an infeasible scenario makes the node infeasible.
**Branch and bound** = the repo's `CaoZavalaAlgo`, only `calc_lbd` replaced. Root + 5 iterations
(`max_iter=4`: the repo stops when its counter exceeds max_iter), UBD given, tol 1e-2.
About 165 BARON solves and 50 small LPs, so up to ~14 h worst case (300 s limit each).
**BARON settings** (scenario solves): MaxTime 300 s, EpsR 2e-3, EpsA 1e-6, FirstLoc 0, everything else
default (all range reduction on); pyomo kills the process at 420 s; a failed solve counts as bound -inf.
The LP uses BARON defaults (no Gurobi on the cluster). Subproblems are solved one after the other.
**Files.**
- `hs_fit.py`: `HsFit` (features, scenario solve, LP fit, `run_node`, data files).
- `run_cz_adapt.py [rounds=5] [iterations=5] [sub s=300] [out dir=results_adapt]`.
  `python run_cz_adapt.py 10 0 300 out` = root only with 10 rounds.
- `cz_adapt.sbatch`: 24 h wall (queue limit not checked), 1 CPU, 8 GB, `inferno`, conda env
  `pyomo-binder`, `baron` on the PATH (preflight stops otherwise). Works in `decomp_srun/fit_hs/adapt_<jobid>/` (outside
  the repo) so `src/*.log` do not mix; data in `.../adapt_<jobid>/out/`; the Slurm `.out` is in
  `decomp_srun/fit_hs/` too. Run `mkdir -p` on that folder once before the first sbatch. Override with
  `sbatch --export=ALL,ROUNDS=10,ITERS=0 cz_adapt.sbatch`. Repo expected at
  `/storage/project/r-jscott319-0/jyang872/decomp`. No checkpoint, but every round is appended to the
  data files at once.
**Data files** (`<out>/`): `rounds.csv` (one line per round of every node: three scenario bounds, total,
best in node, LP prediction, delta, termination of each solve, seconds, points in box), `rounds.jsonl`
(same plus weights and box), `nodes.jsonl` (one line per node), `pool.json`, `summary.json` (LBD after
the root and after each iteration).
**Result so far, root only, local, 10 refit rounds, 300 s limit** (script since replaced by
`run_cz_adapt.py 10 0`): round totals 3,755 (plain), 15,219, -42,366, 15,698, -51,480, 22,397, -39,851,
16,601, 30,089, 28,447, 18,043. Best **30,089** (physics h_s 21,896, plain 3,755, optimum 85,139). 11 of 33
solves hit the time limit (their bounds are valid but may be low). The LP predicted 60,000 to 150,000 each
round, far above the real bounds, because there were few points; erratic rounds. About 1 h of solving
without two rounds with impossible timings (laptop probably asleep). LP time ~0.03 to 0.14 s each.
**Comparison idea:** ADMM or subgradient multipliers with the same 33 global solves (3 + 3x10) at the root,
same BARON limit. With beta only the fit is the textbook cutting-plane Lagrangian dual; the squared terms
and the reuse of points across nodes are the new parts. Not run.
**Not done yet.** Result of the tree run; reuse of unchanged subproblems and the interval bound for a
change of weights; stabilizing the fit (smaller trust region, beta only, extra local-solve points).
**Smoke test** (2 rounds, 1 iteration, 15 s limit, local): ran end to end, files written.

### Results (cost) - earlier direct-solve work
The scripts and logs behind these numbers (`edunits_reduced.py`, `edunits_potential.py`,
`results/edunits_reduced/`) were deleted on 2026-12-15 to keep the repo to the experiment;
the numbers are kept here only as a record (model before the flowSplit >= 0.1 change).
| what | bound |
|---|---:|
| balances + lam=0 Lagrangean, BARON 60 s/unit (UB of subproblems 2324.6/708.7/708.7) | LB 2908.5 |
| reduced direct model, BARON 300 s | LB 54068.8 (stalled) |
| reduced direct model, Gurobi 600 s | **LB 56777.7** |
| reduced point lifted to full model, max violation 1e-10 | **UB 56848.1** (gap 0.12%) |
| `edunits_potential.py`, ~10 s, LP only | **LB 54320** (gap 4.4%) |

At the optimum y equals the stored y; unit 1 costs ~55365 (I = 34.5 A), units 2 and 3 sit
at the 1 A minimum (~700 each). The saving over 57608.7 is better unit design.

### The custom cut
Stream volume flow F = (14.0067 N + 18.015 W)/1e6 m3/s, concentration C = N/F.
A stream is worth F g(C), g convex, zero at feed concentration. Every unit satisfies

    cost_u >= F_c g(C_c) + F_d g(C_d) - F_i g(C_i)

Summed over units, internal streams cancel; convex g means mixers/recycle only help. So
total cost >= F_clean g(28.5) + F_conc g(2079) = 2.154*9770 + 0.075*443985 = 54320
(flows in L/s, g in cost per L/s; feed 2.229 L/s at 97.5 mol/m3; product flows from the
volume and N balances). Valid for any number of units and any connections.

g comes from an LP (master) with one subproblem per unit type in (C_in, C_conc, C_dil):
find an operating point where value added exceeds phi(C) * F_i, the physics lower bound:
salt moved n >= F_c (C_c - C_in)/(1 - v C_in), then current (incl. back-diffusion), then
cost minimised over membrane width (closed form, proportional to flow).

### Caveats
- Unit cuts only checked on samples (2e7 random points, worst violation 0.05% -> safe
  value 54291). Not rigorously certified.
- Gap comes from the forced 1 A minimum current on the two idle units; the bound is blind
  to anything a particular network forces. Closing it needs branching (on unit duty or
  stream values) - not yet designed.
- For a single unit the cut is difference-of-convex in y; not yet used inside a y master.
- No upper-bounding method for large networks yet.
- Assumes one salt, identical unit physics, specs on feed and products, no other links.
- BARON has not certified the tight bound (only 54068.8 on the reduced model).

### Next steps / open questions
1. Is the 1 A minimum current physically real, or just a modelling bound? (asked, unanswered)
2. Design the part that adds the network back to close 54320 -> 56848, one unit at a time.
3. Test on a larger network (10-20 units) to see how the gap grows.
4. Certify the unit cut with one global solve of the 3-variable subproblem.

### Cluster tree run of adaptive h_s (job 17339793, 2026-12-18/19, data in `fit_hs/`)
Root 5 rounds, later nodes 1 solve + 1 refit, 30 iterations, 61 nodes, 5.4 h, 300 s limit.
LBD 11,675 (root) -> 55,965, gap 34.3% (old runs, 6.5 h: plain 62,585, physics h_s 76,523).
61% of solve time was in solves that hit the limit. Local check with weights 0 on 8 of its boxes:
learned h_s higher on 7 (e.g. 63,812 vs 11,361). So better per box, but too slow per node.
The full-space optimum lies in an open leaf with bound 60,996 (no contradiction).
**2026-12-19:** the trust region (delta) in `hs_fit.py` is replaced by a squared penalty mu/2 |theta - centre|^2
(mu0 = 2, `MU0` in the sbatch; rules in the `hs_fit.py` header). The text above about delta is the old version.
Smoke test only (3 rounds, 20 s); no real run yet. The no-penalty "ceiling" LP is not implemented.
Later the same day: the root has its own round count (`ROUNDS`, default 10); every other node runs
`CHILD_ROUNDS` (default 2); `FULL_ITERS` now defaults to `ITERS`. Args of `run_cz_adapt.py`: rounds,
iterations, sub s, out, full iterations, mu0, child rounds.

### Cluster run with the squared penalty (job 17365668, 2026-12-19, data in `fit_hs/`)
Root 10 rounds, 2 per later node, 30 iterations, 61 nodes, 5.8 h, mu0 2. LBD 16,352 (root) -> **32,363**,
gap 62.0% (first adaptive run 55,965; plain 62,585; physics h_s 76,523). 25 of 363 solves hit the limit
(36% of solve time). Weights barely moved: median largest change per refit 0.024, leaf weights all below 1;
the LP predicted the child round-2 bound within 1% in 43 of 44 cases. Likely cause (not tested): mu too
high (up to 64), partly raised by time-limited solves making a bound look worse.

### 2026-12-19/20: back to the trust region, combined objective
`hs_fit.py` again uses the trust region (delta0 = 1 in every node; `DELTA0` in the sbatch, arg 6 of
`run_cz_adapt.py`), not the squared penalty. The added term is now built with like terms combined
(`HsFit.added_term`): same function, BARON faster on 3 test subproblems (one solved that the old form
could not). Completing the square on top gave no clear gain. Local root with mu fixed at 0.25 (old
form): best 23,603. No full run of the current code yet.
