# DecompConv — context

Decomposition-based global optimization for two-stage stochastic nonconvex NLP/MINLP.
Problem instances live in `NSPLIB/`. See `README.md`.

Python env: `~/anaconda3/envs/pyomo/bin/python` (no SciPy; gurobipy and BARON available).

## Branch `LLM` — custom decomposition for `EDUnits_nocp` (last worked 2026-12-15)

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
- `NSPLIB/src/main.py`: `sp.source_model = pm` (keeps Params alive; `run_cz_rcf6.py` reads
  the feed data from `sto.source_model`).
- `NSPLIB/src/instances/EDUnits_nocp_rcf6/EDUnits_nocp_rcf6.py`: the whole problem definition
  for the experiment (merged from the old `EDUnits_nocp_rcf` + `cz_rcf6.py` + constants of
  `edunits_reduced.py`, all deleted). First stage = 6 variables rec1..3, cf1..3 (the mixer
  balances are solved in closed form). Contains `const_model`, `feed_and_root`,
  `scenario_model(s, box, feed, hs)` (unit s with all its equations; `hs` = salt-price term
  h_s = (g1+g2+g3)/3 - g_s), `UBD = 85139.2`. Checked equal to the pre-merge versions
  (variables, bounds, constraints, objective).
- `run_cz_rcf6.py [total s] [s per subproblem] [plain]`: driver. The repo's `CaoZavalaAlgo`
  with `scenario_model` subproblems, BARON (600 s, EpsR 2e-3, EpsA 1e-6, FirstLoc 0, other
  options default, i.e. all range reduction on), UBD given, tol 1e-2. `plain` = no h_s.
- `cz_rcf6.sbatch`: cluster script, see below.

### Cluster experiment (prepared 2026-12-15, not yet submitted)
- Repo expected at `/storage/project/r-jscott319-0/jyang872/decomp`; 8 h wall, 1 CPU, 8 GB,
  `inferno`; branch and bound stops starting nodes after 23400 s (a node can take 1 h).
  Conda env `pyomo-binder`; no Gurobi anywhere; `baron` must be on the PATH (the preflight
  stops the job otherwise; add a `module load` line if BARON needs one).
- `sbatch cz_rcf6.sbatch` = with h_s; `sbatch -Jcz_rcf6_plain --export=ALL,MODE=plain cz_rcf6.sbatch`
  = plain objective. Each job works in `runs/<mode>_<jobid>/` so `src/*.log` files do not mix.
- Logs as in the regular CZ method (node table on stdout, `solve.log`; per-scenario lines in
  `lbd.log`/`bd.log`) plus one stdout line per scenario solve. No checkpoint.
- Full-space BARON on this model (plain objective, 1 h limit, stopped by hand at 877 s):
  LB 31942.2, UB 85139.5 (found in preprocessing), gap ~63%, bound stalled after 30 s.
- Open: UBD 85139.2 differs from the 56848.1 below; probably flowSplit >= 0.1 and the model
  change, not checked.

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
