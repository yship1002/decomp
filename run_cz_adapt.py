"""
Cao & Zavala branch and bound on EDUnits_nocp_rcf6 with a data-driven h_s (see hs_fit.py).

What is the repo's, unchanged: node list, best-bound-first selection, bisection of the variable with
the largest width relative to the root box, fathoming, gap test, given UBD (no upper bounding).
What is new: the lower bound of a node. The root runs ROUNDS rounds, every other node 1 solve + 1 refit for its children; with full iterations > 0
the nodes of those iterations run CHILD_ROUNDS rounds (solve the 3 scenario
subproblems with BARON, refit the weights by LP). Round 1 of the root uses weights 0 (= plain CZ); a
child starts from its parent's best weights. The node bound is the best round total, and at least the
parent's bound. Per-scenario bound inheritance is NOT used (the weights differ between nodes).

Run:  python run_cz_adapt.py [root rounds] [B&B iterations after the root] [seconds per subproblem] [out dir] [full iterations] [delta0] [child rounds]
      python run_cz_adapt.py 5 5 300 results_adapt     5 root rounds, 2 per child, root + 5 iterations
      python run_cz_adapt.py 10 0 300 results_root     root node only, 10 rounds
      python run_cz_adapt.py 5 30 300 out 5            first 5 iterations 2 rounds per child, later nodes 1 solve + 1 refit
Output: <out dir>/rounds.csv (one line per round of every node), rounds.jsonl (same with weights),
        nodes.jsonl (one line per node), pool.json (stored points), summary.json.
"""
import json
import sys
import time

from NSPLIB.src.instances.EDUnits_nocp_rcf6 import EDUnits_nocp_rcf6 as c
from NSPLIB.src.instances.EDUnits_nocp_rcf6.EDUnits_nocp_rcf6 import const_model
from src.models.cz_model import CaoZavalaAlgo, CaoZavalaModel
from hs_fit import HsFit, ZERO

UBD = c.UBD
arg = lambda i, default: type(default)(sys.argv[i]) if len(sys.argv) > i else default
ROUNDS, ITERS, SUB, OUT = arg(1, 10), arg(2, 10 ** 6), arg(3, 60), arg(4, 'results_adapt')
DELTA0 = arg(6, 1.0)                               # trust region each node starts with (see hs_fit.py)
CHILD_ROUNDS = arg(7, 2)                           # rounds of every node after the root (ROUNDS is the root's)
FULL_ITERS = arg(5, 0)                             # iterations with CHILD_ROUNDS rounds per node; later nodes: 1 solve + 1 refit
TOTAL = 10 ** 9                                    # soft limit (s) for starting a new iteration


class AdaptModel(CaoZavalaModel):
    """No auxiliary models: the scenario subproblems are built inside HsFit for every solve."""

    def _build_aux_models(self):
        pass

    def update_y_bound_aux(self, y_bound):
        self.y_bound = y_bound


class AdaptAlgo(CaoZavalaAlgo):
    def __init__(self, model, fitter, **kwargs):
        super().__init__(model, **kwargs)
        self.fitter = fitter

    def calc_lbd(self, node, **kwargs):
        parent = node.parent
        theta0 = parent.theta if parent is not None else ZERO
        parent_lbd = parent.lbd if parent is not None else float('-inf')
        best, theta, lbd, wall = self.fitter.run_node(
            node.idx, parent.idx if parent is not None else None, node.bound, theta0, parent_lbd)
        node.theta = theta
        node.lbd = lbd
        node.lbd_scenario = {}
        node.add_time('lbd', wall)
        self.total_cpu_time += wall
        return lbd


def main():
    sto = const_model()
    feed, root = c.feed_and_root(sto.source_model, sto.y_bound)
    m = AdaptModel.from_sto_m(sto)
    m.y_bound = {k: list(v) for k, v in root.items()}
    m.build()
    fitter = HsFit(feed, root, OUT, sub=SUB, rounds=ROUNDS, child_rounds=CHILD_ROUNDS, delta0=DELTA0,
                   full_nodes=1 + 2 * FULL_ITERS)   # root + 2 children per iteration
    alg = AdaptAlgo(m, fitter, solver='baron')
    print(f'adaptive h_s; {ROUNDS} rounds at the root, {CHILD_ROUNDS} per later node; {ITERS} iterations after the root; UBD {UBD}; '
          f'{SUB} s per subproblem; output {OUT}', flush=True)
    t0 = time.time()
    # max_iter = ITERS - 1: the repo stops when its iteration counter exceeds max_iter
    alg.solve(max_iter=ITERS - 1, max_time=TOTAL, tol=1e-2, ubd_provided=UBD)
    summary = {'rounds': ROUNDS, 'child_rounds': CHILD_ROUNDS, 'iterations': ITERS, 'sub_seconds': SUB, 'ubd': UBD, 'delta0': DELTA0,
               'lbd_after_each_iteration': list(alg.res.lbds), 'wall_seconds': time.time() - t0}
    open(f'{OUT}/summary.json', 'w').write(json.dumps(summary, indent=1))
    print('lower bound after the root and after each iteration:', summary['lbd_after_each_iteration'])


if __name__ == '__main__':
    main()
