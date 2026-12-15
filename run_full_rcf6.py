"""
BARON on the full-space EDUnits_nocp_rcf6 model (all three units at once, plain objective;
the salt-price term h_s cancels in the sum, so it plays no role here).

Run:  python run_full_rcf6.py [time limit in seconds] [relative gap]
BARON's own log is printed as it goes; the result is summarised at the end.
"""
import sys
import time

import pyomo.environ as pyo

from NSPLIB.src.instances.EDUnits_nocp_rcf6.EDUnits_nocp_rcf6 import UBD, const_model

LIMIT = float(sys.argv[1]) if len(sys.argv) > 1 else 3600
GAP = float(sys.argv[2]) if len(sys.argv) > 2 else 1e-3

sto = const_model()
m = sto.pyomo_model
print(f'BARON, full space: {sum(1 for _ in m.component_data_objects(pyo.Var))} variables, '
      f'{sum(1 for _ in m.component_data_objects(pyo.Constraint, active=True))} constraints; '
      f'time limit {LIMIT:.0f} s, relative gap {GAP:g}', flush=True)

opt = pyo.SolverFactory('baron')
opt.options.update({'MaxTime': LIMIT, 'EpsR': GAP, 'EpsA': 1e-6})
t0 = time.time()
res = opt.solve(m, tee=True, load_solutions=False)
wall = time.time() - t0
lb, ub = res.problem.lower_bound, res.problem.upper_bound
print('\n==== result ====')
print(f'wall time        {wall:.1f} s')
print(f'termination      {res.solver.termination_condition}')
print(f'lower bound      {lb}')
print(f'upper bound      {ub}   (given UBD {UBD})')
if lb is not None and ub:
    print(f'relative gap     {(ub - lb) / abs(ub):.4%}')
try:
    m.solutions.load_from(res)
    print('first-stage y    ' + ', '.join(f'{k} {pyo.value(m.y[k]):.5f}' for k in m.y))
except Exception:
    print('no solution loaded')
