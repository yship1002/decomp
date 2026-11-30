"""
Parallel point sampling for ONE scenario (10 CPUs, BARON capped at 30 s per point) using the samplingED.py sample.
TIGHT feasibility tolerance (AbsConFeasTol = FEAS_TOL = 1e-6); every returned solution is re-checked in Pyomo.

SAMPLE  : samplingED.sampleEdMoleFlowDOF copied line for line (numpy default_rng(SEED=42), N_SAMPLES=100000):  nInH2O log-uniform (flow 15000-250000 L/d), concIn log-uniform (1366-15000 mg/L),
          cf log-uniform (1.05-30), rec uniform (0.03-0.95), rN = rec, rH2O = rec/cf, rows kept where (0 < rH2O < 1) & (rN > rH2O) & (rN < 1).
          N_SAMPLES MUST stay 100000 and SEED 42 to reproduce samplingED's points (the arrays are drawn one after another, so a different N gives different points).
OUTLETS : the 4 outlet mol flows of the unit of scenario s are back-calculated from the unit INLET (nInN, nInH2O) exactly as in samplingED's DOF definition:
              concentrate: N_c = rN * nInN,  W_c = rH2O * nInH2O        dilute: N_d = nInN - N_c,  W_d = nInH2O - W_c
          and FIXED in the model: scenario 1 -> streams (2 dilute, 3 concentrate); scenario 2 -> (5 concentrate, 6 dilute); scenario 3 -> (7 concentrate, 8 dilute).
PROBLEM : min f_s(y, x_s)  s.t.  ONLY the scenario-s (second-stage, unit-local) constraints.  The FIRST-STAGE constraints (mixers, purity specs, concentration caps, overall balances) are
          DEACTIVATED: a sampled first-stage point is only mapped to its objective, whether it satisfies the first-stage constraints is irrelevant for the training label.
          The remaining first-stage variables (inlet stream etc.) and x_s are free.
BOUNDS  : a fixed outlet outside the variable bounds of the model (M.y[name].bounds, read from the model, so they follow EDUnits_nocp.py) is labelled out_of_bound (infeasible, label inf) without a solve,
          because a fixed variable outside its bounds is not accepted by Pyomo / is infeasible by definition.  NOTE: the model derives the bounds of streams 2 and 7 (<= feed N / W) from the overall
          flowsheet balance, so for scenarios 1 and 3 this removes points whose outlet exceeds the plant feed.
SOLVER  : BARON, MaxTime = 30 s per point, EpsR 1e-2, AbsConFeasTol 1e-6; every solve starts from the same initial point.
          "optimal" is accepted only if the loaded solution violates no constraint / bound by more than VIOL_TOL and its cost matches BARON's upper bound;
          otherwise status "inconsistent" (feasible = null, label = null: DROP these rows in training).
          optimal -> label = cost;  infeasible (proven) -> inf;  timeout -> labelled INFEASIBLE (feasible = false, label inf; lower_bound / upper_bound / has_incumbent still saved);  error -> retried once, chunk
          NOT recorded if it still fails (redone on resume).

Output (OUT_DIR): EDUnits_nocp_<s>_pts_ED_tol1e-6.jsonl     one line per sampled point (status, feasible, label, y = 4 outlet mol flows, q = (flow, conc, cf, rec), box = [sample index], inlet mol flows)
                  EDUnits_nocp_<s>_pts_ED_tol1e-6.progress  one line per finished chunk (resume: finished chunks are skipped; delete both files to start over)
Usage:  python sample_points_ED.py <scenario 1|2|3>            ($SLURM_CPUS_PER_TASK workers, default 10)
Test:   MAX_POINTS=50 SAMPLE_OUT=/tmp/x python sample_points_ED.py 1      (only the first MAX_POINTS of the 100000 points; the progress file records MAX_POINTS so a test run cannot be resumed as a full run)
"""
import os, sys, json, time, importlib, signal, tempfile, multiprocessing as mp
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ["OMP_NUM_THREADS"] = "1"; os.environ["OPENBLAS_NUM_THREADS"] = "1"; os.environ["MKL_NUM_THREADS"] = "1"
os.environ["PATH"] = os.path.dirname(sys.executable) + os.pathsep + os.environ["PATH"]
import numpy as np
import pyomo.environ as pyo
from pyomo.opt import TerminationCondition as TC
from pyomo.core.expr import identify_variables

# ============================== SETTINGS (edit these) ==============================
PROBLEM_MODULE = "NSPLIB.src.instances.EDUnits_nocp.EDUnits_nocp"
OUT_DIR   = "/storage/home/hcoda1/3/jyang872/r-jscott319-0/decomp_srun"
N_SAMPLES = 100000                 # samplingED.py N_SAMPLES (do not change if the points must equal samplingED's)
SEED      = 42                     # samplingED.py SEED
N_PROC    = 10                     # worker processes (overridden by $SLURM_CPUS_PER_TASK)
BARON_EXE = "/storage/home/hcoda1/3/jyang872/r-jscott319-0/privatemodule/baron/baron"            # missing path (e.g. local test) -> baron on PATH
BARON_LIC = "/storage/home/hcoda1/3/jyang872/r-jscott319-0/privatemodule/baron/baronlice.txt"    # None / missing -> default
SAMPLE_TIME = 30                   # BARON time limit (s) per point
FEAS_TOL  = 1e-6                   # BARON absolute constraint feasibility tolerance (the earlier data set used 1e-2)
BARON_OPTIONS = {"MaxTime": SAMPLE_TIME, "EpsR": 1e-2, "EpsA": 1e-6, "TDo": 0, "AbsConFeasTol": FEAS_TOL}
VIOL_TOL  = 1e-5                   # largest constraint / bound violation accepted in the returned solution
OBJ_TOL   = 1e-2                   # largest relative difference between the solution's cost and BARON's upper bound
CHUNK     = 100                    # points per task (unit of parallelism and of resume)
LOG_EVERY = 60
WALL_HOURS = 12                    # keep equal to #SBATCH -t in sample_points_ED.sbatch (env SAMPLE_WALL_HOURS overrides; 0 = no limit)
WALL_MARGIN_MIN = 10               # stop this many minutes BEFORE the limit so the run ends cleanly; submit the same command again to resume
SCENARIO_OUTLETS = {1: [2, 3], 2: [5, 6], 3: [7, 8]}
CONC_SECOND = {1: True, 2: False, 3: False}   # is the SECOND outlet (N_b, W_b) the concentrate?  unit1: (2 dilute, 3 concentrate); unit2: (5 conc, 6 dil); unit3: (7 conc, 8 dil)
# samplingED.py constants and bounds
MOLW_N, RHO_H2O, MOLW_H2O = 14.0067, 1e6, 18.015
C_H2O = RHO_H2O / MOLW_H2O
FLOW_MIN, FLOW_MAX = 15000.0, 250000.0           # L/d
CONC_MIN, CONC_MAX = 1366.0, 15000.0             # mg/L
CF_MIN, CF_MAX = 1.05, 30.0
REC_MIN, REC_MAX = 0.03, 0.95
# ====================================================================================

SS = int(sys.argv[1]) if len(sys.argv) > 1 else 1
assert SS in SCENARIO_OUTLETS, "scenario must be 1, 2 or 3"
N_PROC = int(os.environ.get("SLURM_CPUS_PER_TASK", N_PROC))
CHUNK = int(os.environ.get("CHUNK", CHUNK))
MAX_POINTS = int(os.environ["MAX_POINTS"]) if os.environ.get("MAX_POINTS") else None
REPO = os.path.dirname(os.path.abspath(__file__)); os.chdir(REPO); sys.path.insert(0, REPO)
OUT_DIR = os.environ.get("SAMPLE_OUT", OUT_DIR)
OUT_DIR = OUT_DIR if os.path.isabs(OUT_DIR) else os.path.join(REPO, OUT_DIR)
os.makedirs(OUT_DIR, exist_ok=True)
# Pyomo/BARON write temporary files for EVERY solve; keep them next to the results (cluster /tmp can disappear during a long job)
TMP_DIR = os.path.join(OUT_DIR, f"tmp_ED_s{SS}"); os.makedirs(TMP_DIR, exist_ok=True)
os.environ["TMPDIR"] = TMP_DIR; tempfile.tempdir = TMP_DIR
from pyomo.common.tempfiles import TempfileManager
TempfileManager.tempdir = TMP_DIR
WALL_HOURS = float(os.environ.get("SAMPLE_WALL_HOURS", WALL_HOURS))
DEADLINE = time.time() + WALL_HOURS * 3600 - WALL_MARGIN_MIN * 60 if WALL_HOURS > 0 else float("inf")      # workers are forked after this line, so they share it
INSTANCE = PROBLEM_MODULE.split(".")[-1]
DATA_FILE = os.path.join(OUT_DIR, f"{INSTANCE}_{SS}_pts_ED_tol1e-6.jsonl"); PROG_FILE = os.path.join(OUT_DIR, f"{INSTANCE}_{SS}_pts_ED_tol1e-6.progress")
names = [f"mol{x}Stream{k}" for k in SCENARIO_OUTLETS[SS] for x in "NW"]


# ---------------------------------------------------------------- the samplingED sample
def sample_ed_mole_flow_dof(n, seed):
    """samplingED.sampleEdMoleFlowDOF, copied line for line."""
    rng = np.random.default_rng(seed)
    v_in_min, v_in_max = FLOW_MIN / (1000 * 86400), FLOW_MAX / (1000 * 86400)
    n_in_h2o = 10 ** rng.uniform(np.log10(v_in_min * C_H2O), np.log10(v_in_max * C_H2O), n)
    conc_in = 10 ** rng.uniform(np.log10(CONC_MIN), np.log10(CONC_MAX), n)           # mg/L
    n_in_n = conc_in * n_in_h2o / (C_H2O * MOLW_N)
    cf = 10 ** rng.uniform(np.log10(CF_MIN), np.log10(CF_MAX), n)
    rec = rng.uniform(REC_MIN, REC_MAX, n)
    r_n = rec
    r_h2o = rec / cf
    valid = (r_h2o > 0) & (r_h2o < 1) & (r_n > r_h2o) & (r_n < 1)
    return n_in_n, n_in_h2o, r_n, r_h2o, valid


_nN, _nW, _rN, _rW, _valid = sample_ed_mole_flow_dof(N_SAMPLES, SEED)
_mask = _valid & np.isfinite(_rN) & np.isfinite(_rW)
NIN_N, NIN_W, R_N, R_W = _nN[_mask], _nW[_mask], _rN[_mask], _rW[_mask]
N_TOTAL = len(NIN_N) if MAX_POINTS is None else min(MAX_POINTS, len(NIN_N))
N_CHUNKS = (N_TOTAL + CHUNK - 1) // CHUNK
FLOW_IN = NIN_W / C_H2O * 1000 * 86400                      # L/d   (samplingED.moleToVolumetric)
CONC_IN = NIN_N / (NIN_W / C_H2O) * MOLW_N                   # mg/L
CF_S, REC_S = R_N / R_W, R_N                                 # cf = rN / rH2O, rec = rN


def to_outlets(a, b):
    """points a..b-1 -> (b-a, 4) outlet mol flows in the order of SCENARIO_OUTLETS[SS]:  (dilute N, W, concentrate N, W) if CONC_SECOND else (concentrate N, W, dilute N, W)."""
    nc, wc = R_N[a:b] * NIN_N[a:b], R_W[a:b] * NIN_W[a:b]
    nd, wd = NIN_N[a:b] - nc, NIN_W[a:b] - wc
    return np.stack([nd, wd, nc, wc] if CONC_SECOND[SS] else [nc, wc, nd, wd], axis=1)


# ---------------------------------------------------------------- model: scenario-s constraints only
def build_model():
    sm = importlib.import_module(PROBLEM_MODULE).const_model()
    m = sm.pyomo_model; scenarios = list(sm.scenarios); assert SS in scenarios
    prefix = lambda s: "g_0_scenario_" if s == 0 else f"g_{s}_"
    all_cons = list(m.component_objects(pyo.Constraint, active=True))
    SC = {s: [c for c in all_cons if c.name.startswith(prefix(s))] for s in scenarios}
    SC1 = [c for c in all_cons if c.name.startswith("g_0_") and not c.name.startswith("g_0_scenario_")]       # first-stage constraints
    assert sum(len(v) for v in SC.values()) + len(SC1) == len(all_cons)
    m.obj.deactivate()
    for c in SC1: c.deactivate()                                                      # NO first-stage constraints
    for t in scenarios:
        for c in SC[t]: c.activate() if t == SS else c.deactivate()
    return sm, m, len(SC1), len(SC[SS])


SM, M, N_FIRST_OFF, N_SCEN_ON = build_model()
M.f_obj = pyo.Objective(expr=SM.obj_expr[SS], sense=pyo.minimize)
SOLVER = pyo.SolverFactory("baron", executable=BARON_EXE) if BARON_EXE and os.path.exists(BARON_EXE) else pyo.SolverFactory("baron")
SOLVE_OPTIONS = dict(BARON_OPTIONS)
if BARON_LIC and os.path.exists(BARON_LIC): SOLVE_OPTIONS["LicName"] = BARON_LIC
if not SOLVER.available(exception_flag=False): sys.exit("Pyomo cannot find the baron executable (BARON_EXE / PATH)")
BOUNDS = {n: M.y[n].bounds for n in names}                    # bounds of the 4 fixed variables, read from the model


def out_of_bound(p):
    return [n for d, n in enumerate(names) if not ((BOUNDS[n][0] is None or p[d] >= BOUNDS[n][0]) and (BOUNDS[n][1] is None or p[d] <= BOUNDS[n][1]))]


CONS = list(M.component_data_objects(pyo.Constraint, active=True))
CON_VARS = list({id(v): v for c in CONS for v in identify_variables(c.body)}.values())
ALL_VARS = list(M.component_data_objects(pyo.Var))
INIT = [v.value for v in ALL_VARS]                              # initial point, restored before every solve (results do not depend on earlier points)


def max_violation():
    """largest violation of any active constraint or variable bound at the loaded solution (inf if something has no value)."""
    worst = 0.0
    for c in CONS:
        b = pyo.value(c.body, exception=False)
        if b is None or not np.isfinite(b): return float("inf")
        if c.has_lb(): worst = max(worst, pyo.value(c.lower) - b)
        if c.has_ub(): worst = max(worst, b - pyo.value(c.upper))
    for v in CON_VARS:
        if v.value is None: return float("inf")
        if v.lb is not None: worst = max(worst, v.lb - v.value)
        if v.ub is not None: worst = max(worst, v.value - v.ub)
    return float(worst)


def _bnd(v):
    return float(v) if v is not None and np.isfinite(v) and abs(v) < 1e20 else None


def solve_point(p):
    """status: optimal | inconsistent | infeasible | timeout | error:*.  label = f_s at the fixed point (optimal only)."""
    for v, x0 in zip(ALL_VARS, INIT):
        if not v.fixed: v.set_value(x0, skip_validation=True)
    for n, v in zip(names, p): M.y[n].fix(float(v))
    out = dict(status="error", label=None, f_value=None, lower_bound=None, upper_bound=None, max_violation=None)
    try:
        r = SOLVER.solve(M, tee=False, load_solutions=False, options=dict(SOLVE_OPTIONS)); tc = r.solver.termination_condition
        try: out["lower_bound"], out["upper_bound"] = _bnd(r.problem.lower_bound), _bnd(r.problem.upper_bound)
        except Exception: pass
        if tc in (TC.optimal, TC.globallyOptimal, TC.locallyOptimal):
            M.solutions.load_from(r)
            f, w, ub = float(pyo.value(M.f_obj.expr)), max_violation(), out["upper_bound"]
            out["f_value"], out["max_violation"] = f, (w if np.isfinite(w) else None)
            if w <= VIOL_TOL and (ub is None or abs(f - ub) <= OBJ_TOL * max(abs(ub), 1.0)): out["status"], out["label"] = "optimal", f
            else: out["status"] = "inconsistent"
        elif tc in (TC.infeasible, TC.invalidProblem): out["status"] = "infeasible"
        else: out["status"] = "timeout"
    except Exception as e: out["status"] = "error:" + type(e).__name__
    return out


def do_chunk(c):
    """points c*CHUNK .. (c+1)*CHUNK-1: returns (chunk, counts, JSON lines of ALL points, why); why = "ok" | "deadline" (chunk discarded, redone on resume) | "error" (chunk discarded, redone on resume)."""
    a, b = c * CHUNK, min((c + 1) * CHUNK, N_TOTAL)
    P = to_outlets(a, b)
    counts = {}; lines = []
    for k in range(len(P)):
        if time.time() > DEADLINE: return c, counts, None, "deadline"
        t0 = time.time(); i = a + k
        oob = out_of_bound(P[k])
        if oob: out = dict(status="out_of_bound", label=None, f_value=None, lower_bound=None, upper_bound=None, max_violation=None)      # not solved
        else:
            out = solve_point(P[k])
            if out["status"].startswith("error"): out = solve_point(P[k])           # one retry of a solver error
        st = out["status"]; counts[st] = counts.get(st, 0) + 1
        # feasible (classifier label): optimal -> True, timeout / infeasible / out_of_bound -> False, inconsistent / error -> None
        feas = True if st == "optimal" else False if st in ("timeout", "infeasible", "out_of_bound") else None
        rec = dict(scenario=SS, vars=names, box=[i], status=st, feasible=feas, label=(float("inf") if feas is False else out["label"]),
                   y={n: float(v) for n, v in zip(names, P[k])}, seconds=round(time.time() - t0, 3),
                   q=dict(flow=float(FLOW_IN[i]), conc=float(CONC_IN[i]), cf=float(CF_S[i]), rec=float(REC_S[i])),
                   inlet=dict(nInN=float(NIN_N[i]), nInH2O=float(NIN_W[i]), rN=float(R_N[i]), rH2O=float(R_W[i])))
        if oob: rec["out_of_bound_vars"] = oob
        if st == "optimal": rec.update(label_type="baron_global", lower_bound=out["lower_bound"], upper_bound=out["upper_bound"], max_violation=out["max_violation"])
        if st == "inconsistent": rec.update(f_value=out["f_value"], lower_bound=out["lower_bound"], upper_bound=out["upper_bound"], max_violation=out["max_violation"])
        if st == "timeout": rec.update(lower_bound=out["lower_bound"], upper_bound=out["upper_bound"], has_incumbent=out["upper_bound"] is not None)
        lines.append(json.dumps(rec))
    if any(kk.startswith("error") for kk in counts): return c, counts, None, "error"
    return c, counts, lines, "ok"


def _sig():
    return dict(n_samples=N_SAMPLES, seed=SEED, n_total=N_TOTAL, chunk_size=CHUNK, max_time=SAMPLE_TIME, feas_tol=FEAS_TOL, timeout_feasible=False, bounds={n: list(BOUNDS[n]) for n in names})


def read_done():
    done = {}
    if os.path.exists(PROG_FILE):
        for line in open(PROG_FILE):
            try: r = json.loads(line)
            except Exception: continue
            if r.get("sig") != _sig(): sys.exit(f"{PROG_FILE} was written with a different sample / chunk size / time limit / variable bounds; move or delete it and {DATA_FILE}")
            done[r["chunk"]] = r["counts"]
    return done


def main():
    done = read_done(); todo = [c for c in range(N_CHUNKS) if c not in done]
    tot = {}
    for cnt in done.values():
        for k, v in cnt.items(): tot[k] = tot.get(k, 0) + v
    print(f"[points-ED] scenario {SS}: {N_TOTAL} samplingED points (seed {SEED}), {N_CHUNKS} chunks of {CHUNK}, {len(done)} done, {N_PROC} processes, BARON MaxTime {SAMPLE_TIME}s, AbsConFeasTol {FEAS_TOL:g}; "
          f"{N_FIRST_OFF} first-stage constraints OFF, {N_SCEN_ON} scenario-{SS} constraints ON; fixed-variable bounds {BOUNDS}", flush=True)
    t_all = t_log = time.time(); k = 0; n_skip = {}
    fd, fp = open(DATA_FILE, "a"), open(PROG_FILE, "a")
    with mp.get_context("fork").Pool(N_PROC) as pool:
        def _stop(*a): raise SystemExit("SIGTERM received: stopping (finished chunks are saved; run again to resume)")
        signal.signal(signal.SIGTERM, _stop)
        try:
            for c, counts, lines, why in pool.imap_unordered(do_chunk, todo):
                if why != "ok":      # not finished: nothing written, chunk NOT marked done, so a re-run redoes it
                    n_skip[why] = n_skip.get(why, 0) + 1
                    if why == "error": print(f"[points-ED] chunk {c}: solver ERROR rows {counts} -> chunk NOT recorded, will be retried on the next run", flush=True)
                    continue
                for ln in lines: fd.write(ln + "\n")
                fd.flush(); os.fsync(fd.fileno())
                fp.write(json.dumps(dict(chunk=c, sig=_sig(), counts=counts)) + "\n"); fp.flush(); os.fsync(fp.fileno())
                k += 1
                for kk, v in counts.items(): tot[kk] = tot.get(kk, 0) + v
                if time.time() - t_log > LOG_EVERY:
                    t_log = time.time(); el = t_log - t_all; rate = k / el
                    print(f"[points-ED] {k}/{len(todo)} chunks in {el / 60:.1f} min (ETA {(len(todo) - k) / rate / 3600:.2f} h) totals {tot}", flush=True)
        finally:
            fd.close(); fp.close(); pool.terminate()
    left = sum(n_skip.values())
    if left: print(f"[points-ED] scenario {SS} STOPPED after {(time.time() - t_all) / 60:.1f} min with {left} of {len(todo)} chunks NOT finished {n_skip}: totals so far {tot}.  Submit the same command again to resume.", flush=True)
    else: print(f"[points-ED] scenario {SS} DONE in {(time.time() - t_all) / 60:.1f} min: totals {tot}", flush=True)


if __name__ == "__main__":
    main()
