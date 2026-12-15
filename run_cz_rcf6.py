"""
The repo's Cao & Zavala branch and bound (CaoZavalaAlgo) on EDUnits_nocp with its six
degrees of freedom (rec1..3, cf1..3) and flowSplit >= 0.1.

What is the repo's, unchanged: node list, best-bound-first selection, bisection of the
variable with the largest width relative to the root box, per-scenario bound inheritance,
fathoming, gap test, scenario subproblems solved one after the other.
What is specific here:
  - scenario subproblem = EDUnits_nocp_rcf6.scenario_model (original unit model, explicit bounds),
    optionally with the salt-price term h_s      (python run_cz_rcf6.py ... plain  -> no h_s)
  - upper bound given from the start (ubd_provided), no upper bounding
  - BARON solves each scenario globally: time limit per subproblem, relative gap 2e-3

Run:  python run_cz_rcf6.py [total seconds] [seconds per subproblem] [plain]
"""
import sys
import time

import pyomo.environ as pyo

from NSPLIB.src.instances.EDUnits_nocp_rcf6 import EDUnits_nocp_rcf6 as c
from NSPLIB.src.instances.EDUnits_nocp_rcf6.EDUnits_nocp_rcf6 import const_model
from src.models.cz_model import CaoZavalaAlgo, CaoZavalaModel

UBD = c.UBD
HS = 'plain' not in sys.argv[1:]
SOLVER = 'baron'
TOTAL = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 79200
SUB = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].isdigit() else 600


class Solver:
    def __init__(self, solver, wall):
        self.termination_condition = solver.termination_condition
        self.status = solver.status
        self.time = wall


class Result:
    """The few fields the repo's CZ code reads from a solver result (this Pyomo version's Gurobi
    result lacks 'Iterations', 'Timing info' and solver.time)."""

    def __init__(self, res, lb, ub, wall):
        self.solver = Solver(res.solver, wall)
        self.problem = [{'Lower bound': lb, 'Upper bound': ub, 'Iterations': 0, 'Wall time': wall}]
        self.timing = {'wall_time': wall}

    def __getitem__(self, key):
        return {'Problem': self.problem, 'Timing info': self.timing}[key]


class EDModel(CaoZavalaModel):
    """CZ model whose scenario subproblems are EDUnits_nocp_rcf6.scenario_model, rebuilt for each box
    (the bounds of its intermediate variables depend on the box)."""
    feed = None

    def _make(self, s, box):
        model = c.scenario_model(s, box, self.feed, hs=HS, x_set=self.x_set)
        model.scenario = s
        return model

    def _build_aux_models(self):
        self.aux_models['lbd'] = {s: self._make(s, self.y_bound) for s in self.scenarios}

    def update_y_bound_aux(self, y_bound):
        self.y_bound = y_bound
        for s in self.scenarios:
            self.aux_models['lbd'][s] = self._make(s, y_bound)


def main():
    sto = const_model()
    feed, root = c.feed_and_root(sto.source_model, sto.y_bound)
    m = EDModel.from_sto_m(sto)
    m.feed = feed
    m.y_bound = {k: list(v) for k, v in root.items()}        # tightened root box
    m.build()

    alg = CaoZavalaAlgo(m, solver=SOLVER)
    wrapper = alg.solver._solver                             # the repo's solver wrapper

    def solve_scenario(model, **kwargs):                     # same call, our time limit and gap
        opt = wrapper.solver
        opt.options.update({'MaxTime': SUB, 'EpsR': 2e-3, 'EpsA': 1e-6, 'FirstLoc': 0})
        t0 = time.time()
        res = opt.solve(model, tee=False, load_solutions=False)
        try:
            model.solutions.load_from(res)
        except Exception:                                    # no feasible point found
            pass
        lb = res.problem.lower_bound
        if str(res.solver.termination_condition) in ('infeasible', 'infeasibleOrUnbounded'):
            lb = float('inf')
        lb = float('-inf') if lb is None else lb
        print(f'    scenario {model.scenario}: bound {lb:11.1f}  {str(res.solver.termination_condition):13s}'
              f' {time.time() - t0:5.0f}s', flush=True)
        return Result(res, lb, res.problem.upper_bound, time.time() - t0)
    wrapper.solve = solve_scenario

    print(f'{SOLVER}; h_s {"on" if HS else "off"}; UBD {UBD}; {SUB} s per subproblem; {TOTAL} s in total', flush=True)
    alg.solve(max_iter=1e8, max_time=TOTAL, tol=1e-2, ubd_provided=UBD)


if __name__ == '__main__':
    main()
