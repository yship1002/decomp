"""
Parallel point sampling for ONE scenario (10 CPUs, BARON capped at 30 s per point) on the flowsheet's 5 free variables.
TIGHT feasibility tolerance (AbsConFeasTol = FEAS_TOL = 1e-6); every returned solution is re-checked in Pyomo.

SAMPLE  : FLOWSHEET sampling, the SAME points for all three scenarios (same seed).  With the first-stage constraints of EDUnits_nocp
          and each unit's mass balance (inlet = concentrate + dilute) all 16 stream flows y follow from 5 free variables:
              N7 = fixed by conTonsN,  N2 = N_feed - N7,  W2 = W_feed - W7          (overall balances)
              N3 = N7 + N6, W3 = W7 + W6   (mixer 1 + unit 1),   N5 = N7 + N8, W5 = W7 + W8   (unit 3)
              N1 = N_feed + N6, W1 = W_feed + W6   (mixer 1),    N4 = N3 + N8, W4 = W3 + W8   (mixer 2)
          free:  W7 UNIFORM on the interval the stream-7 constraints allow (purity >= 30000, cap <= 40000 mg/L);
                 recycles N6, W6, N8, W8 LOG-UNIFORM between their ORIGINAL variable bounds (M.y bounds).
          Feed, N7 and the W7 interval are read from the model's (linear) first-stage constraints.  A draw is kept only if all 16 y lie
          inside their bounds and ALL first-stage constraints hold (tolerance FS_TOL); draws continue until N_SAMPLES are kept.
          Every first-stage-feasible design with balanced units (including the global optimum) can be drawn; a point that is not
          balanced or not first-stage feasible can never be part of a feasible design, so nothing feasible is excluded.
OUTLETS : scenario s fixes its unit's 4 outlets from the point: scenario 1 -> streams (2 dilute, 3 concentrate);
          scenario 2 -> (5 concentrate, 6 dilute); scenario 3 -> (7 concentrate, 8 dilute).  Record k of every scenario is the same flowsheet point.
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

Output (OUT_DIR): EDUnit_S<s>.jsonl     one line per sampled point (status, feasible, label, y = 4 outlet mol flows, dof = the 5 free variables,
                                        q = unit (flow, conc, cf, rec), box = [sample index, same for all scenarios], inlet mol flows)
                  EDUnit_S<s>.progress  one line per finished chunk (resume: finished chunks are skipped; delete both files to start over)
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
N_SAMPLES = 100000                 # KEPT flowsheet points (inside all y bounds and first-stage feasible); the same points for every scenario
SEED      = 42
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
MOLW_N, RHO_H2O, MOLW_H2O = 14.0067, 1e6, 18.015
C_H2O = RHO_H2O / MOLW_H2O
FS_TOL = 1e-9                      # first-stage constraint tolerance when accepting a sampled flowsheet point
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
DATA_FILE = os.path.join(OUT_DIR, f"EDUnit_S{SS}.jsonl"); PROG_FILE = os.path.join(OUT_DIR, f"EDUnit_S{SS}.progress")
names = [f"mol{x}Stream{k}" for k in SCENARIO_OUTLETS[SS] for x in "NW"]


def log_uniform(rng, lo_hi, n):
    return 10 ** rng.uniform(np.log10(lo_hi[0]), np.log10(lo_hi[1]), n)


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
    return sm, m, SC1, len(SC[SS])


SM, M, FIRST_CONS, N_SCEN_ON = build_model()
N_FIRST_OFF = len(FIRST_CONS)
M.f_obj = pyo.Objective(expr=SM.obj_expr[SS], sense=pyo.minimize)
SOLVER = pyo.SolverFactory("baron", executable=BARON_EXE) if BARON_EXE and os.path.exists(BARON_EXE) else pyo.SolverFactory("baron")
SOLVE_OPTIONS = dict(BARON_OPTIONS)
if BARON_LIC and os.path.exists(BARON_LIC): SOLVE_OPTIONS["LicName"] = BARON_LIC
if not SOLVER.available(exception_flag=False): sys.exit("Pyomo cannot find the baron executable (BARON_EXE / PATH)")
BOUNDS = {n: M.y[n].bounds for n in names}                    # bounds of the 4 fixed variables, read from the model


def out_of_bound(p):
    return [n for d, n in enumerate(names) if not ((BOUNDS[n][0] is None or p[d] >= BOUNDS[n][0]) and (BOUNDS[n][1] is None or p[d] <= BOUNDS[n][1]))]


# ---------------------------------------------------------------- the sample: flowsheet points from the 5 free variables
Y16 = list(M.y.keys()); YI = {n: i for i, n in enumerate(Y16)}
Y_LO = np.array([M.y[n].lb for n in Y16], dtype=float); Y_HI = np.array([M.y[n].ub for n in Y16], dtype=float)


def first_stage_rows():
    """the (linear) first-stage constraints as rows:  lo <= A y + k <= hi   (y in Y16 order)"""
    from pyomo.repn import generate_standard_repn
    A, K, LO, HI = [], [], [], []
    for comp in FIRST_CONS:
        for c in comp.values():
            r = generate_standard_repn(c.body); assert r.is_linear(), c.name
            a = np.zeros(len(Y16))
            for v, co in zip(r.linear_vars, r.linear_coefs): a[YI[v.index()]] += co
            A.append(a); K.append(float(pyo.value(r.constant)))
            LO.append(-np.inf if c.lower is None else float(pyo.value(c.lower))); HI.append(np.inf if c.upper is None else float(pyo.value(c.upper)))
    return np.array(A), np.array(K), np.array(LO), np.array(HI)


FS_A, FS_K, FS_LO, FS_HI = first_stage_rows()


def rows_on(vars_):
    """rows whose nonzero coefficients are exactly on the given variables"""
    idx = sorted(YI[v] for v in vars_)
    return [r for r in range(len(FS_A)) if sorted(np.flatnonzero(FS_A[r])) == idx]


def solve_single(r, i):
    """single-variable equality row r: value of variable i"""
    assert FS_LO[r] == FS_HI[r]; return (FS_LO[r] - FS_K[r]) / FS_A[r, i]


iN2, iW2, iN7, iW7 = YI["molNStream2"], YI["molWStream2"], YI["molNStream7"], YI["molWStream7"]
N7_FIX = solve_single(rows_on(["molNStream7"])[0], iN7)                                   # conTonsN
r_n, r_w = rows_on(["molNStream2", "molNStream7"]), rows_on(["molWStream2", "molWStream7"])
N_FEED = FS_LO[r_n[0]] - FS_K[r_n[0]]; W_FEED = FS_LO[r_w[0]] - FS_K[r_w[0]]               # overall balances: N2 + N7 = feed
assert np.allclose(FS_A[r_n[0], [iN2, iN7]], 1) and np.allclose(FS_A[r_w[0], [iW2, iW7]], 1)
W7_LO, W7_HI = Y_LO[iW7], Y_HI[iW7]
for r in rows_on(["molNStream7", "molWStream7"]):                                         # purity and cap on stream 7, with N7 fixed
    a_n, a_w = FS_A[r, iN7], FS_A[r, iW7]
    lo, hi = (FS_LO[r] - FS_K[r] - a_n * N7_FIX) / a_w, (FS_HI[r] - FS_K[r] - a_n * N7_FIX) / a_w
    if a_w < 0: lo, hi = hi, lo
    W7_LO, W7_HI = max(W7_LO, lo), min(W7_HI, hi)
RECYCLE = ["molNStream6", "molWStream6", "molNStream8", "molWStream8"]
RECYCLE_BOUNDS = {n: (float(M.y[n].lb), float(M.y[n].ub)) for n in RECYCLE}


def flowsheet(W7, N6, W6, N8, W8):
    """(n, 16) stream flows in Y16 order from the 5 free variables"""
    Y = np.empty((len(W7), len(Y16))); N7 = np.full_like(W7, N7_FIX)
    cols = {"molNStream1": N_FEED + N6, "molWStream1": W_FEED + W6, "molNStream2": N_FEED - N7, "molWStream2": W_FEED - W7,
            "molNStream3": N7 + N6, "molWStream3": W7 + W6, "molNStream4": N7 + N6 + N8, "molWStream4": W7 + W6 + W8,
            "molNStream5": N7 + N8, "molWStream5": W7 + W8, "molNStream6": N6, "molWStream6": W6,
            "molNStream7": N7, "molWStream7": W7, "molNStream8": N8, "molWStream8": W8}
    for n, v in cols.items(): Y[:, YI[n]] = v
    return Y


def make_sample():
    """draw in batches until N_SAMPLES points are kept (all y inside bounds, all first-stage constraints within FS_TOL)"""
    rng = np.random.default_rng(SEED); keep, n_draws = [], 0
    while sum(len(k) for k in keep) < N_SAMPLES:
        W7 = rng.uniform(W7_LO, W7_HI, N_SAMPLES)
        N6, W6, N8, W8 = (log_uniform(rng, RECYCLE_BOUNDS[n], N_SAMPLES) for n in RECYCLE)
        n_draws += N_SAMPLES
        Y = flowsheet(W7, N6, W6, N8, W8)
        g = Y @ FS_A.T + FS_K
        ok = np.all((Y >= Y_LO) & (Y <= Y_HI), axis=1) & np.all((g >= FS_LO - FS_TOL) & (g <= FS_HI + FS_TOL), axis=1)
        keep.append(np.stack([W7, N6, W6, N8, W8], axis=1)[ok])
    return np.concatenate(keep)[:N_SAMPLES], n_draws


DOF, N_DRAWS = make_sample()                                    # (N_SAMPLES, 5): W7, N6, W6, N8, W8
DOF_NAMES = ["molWStream7"] + RECYCLE
Y_ALL = flowsheet(*DOF.T)
P_ALL = Y_ALL[:, [YI[n] for n in names]]                        # this scenario's 4 fixed outlets, in `names` order
_c = 2 if CONC_SECOND[SS] else 0                                # column of the concentrate N in P_ALL
NC, WC, ND, WD = P_ALL[:, _c], P_ALL[:, _c + 1], P_ALL[:, 2 - _c], P_ALL[:, 3 - _c]
NIN_N, NIN_W = NC + ND, WC + WD
R_N, R_W = NC / NIN_N, WC / NIN_W
N_TOTAL = N_SAMPLES if MAX_POINTS is None else min(MAX_POINTS, N_SAMPLES)
N_CHUNKS = (N_TOTAL + CHUNK - 1) // CHUNK
FLOW_IN = NIN_W / C_H2O * 1000 * 86400                      # L/d
CONC_IN = NIN_N / (NIN_W / C_H2O) * MOLW_N                   # mg/L
CF_S, REC_S = R_N / R_W, R_N                                 # cf = rN / rH2O, rec = rN


def to_outlets(a, b):
    """points a..b-1 -> (b-a, 4) outlet mol flows"""
    return P_ALL[a:b]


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
                   y={n: float(v) for n, v in zip(names, P[k])}, dof={n: float(v) for n, v in zip(DOF_NAMES, DOF[i])}, seconds=round(time.time() - t0, 3),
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
    return dict(n_samples=N_SAMPLES, seed=SEED, sampling="flowsheet: W7 uniform, recycles N6 W6 N8 W8 log-uniform in variable bounds", w7=[W7_LO, W7_HI], recycle_bounds={k: list(v) for k, v in RECYCLE_BOUNDS.items()}, n_total=N_TOTAL, chunk_size=CHUNK, max_time=SAMPLE_TIME, feas_tol=FEAS_TOL, timeout_feasible=False, bounds={n: list(BOUNDS[n]) for n in names})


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
    print(f"[points-ED] scenario {SS}: {N_TOTAL} flowsheet points (seed {SEED}, kept from {N_DRAWS} draws; N7 = {N7_FIX:.6g}, W7 in [{W7_LO:.6g}, {W7_HI:.6g}], recycles log-uniform in {RECYCLE_BOUNDS}), {N_CHUNKS} chunks of {CHUNK}, {len(done)} done, {N_PROC} processes, BARON MaxTime {SAMPLE_TIME}s, AbsConFeasTol {FEAS_TOL:g}; "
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
