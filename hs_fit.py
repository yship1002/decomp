"""
Data-driven h_s for EDUnits_nocp_rcf6 (no unit knowledge: alpha = 0).

    h_s(y) = SCALE * sum_i (beta_si u_i + gamma_si u_i^2),   u = y scaled to [0, 1] on the ROOT box
    scenario s solves   min cost_s + mean_t h_t - h_s   on the node box

The three added terms sum to zero for every y and every weight, so the sum of the three
BARON lower bounds is a valid lower bound of the node for any weights.

HsFit.run_node does the rounds of one first-stage node:
    round 1   solve the 3 scenarios with the weights given (parent's best weights; zero at the root)
    then      refit the weights by an LP over the stored points that lie in the node box,
              solve again with the new weights, ...  (rounds at the root, child_rounds in every other node)
    result    the best round total and the weights that gave it
Every solve stores a point (y, cost of unit s alone) in one pool that is shared by all nodes.

Every round is written to <out>/rounds.jsonl and <out>/rounds.csv, every node to <out>/nodes.jsonl,
the pool to <out>/pool.json.

BARON settings of the scenario solves: MaxTime = sub (300 s), EpsR 2e-3, EpsA 1e-6, FirstLoc 0,
everything else default (all range reduction on); pyomo kills the process after sub + 120 s.
The refit is a small convex QP (BARON default options):
    max  sum_s tau_s - mu/2 * sum (theta - centre)^2,   centre = best weights so far
With one stored point per scenario the step is  (mean_t phi_t - phi_s) / mu.
mu starts at mu0 (2: a first step of at most 0.5 per weight) and follows the real solves:
    rounds after the first of a node:  ratio = (total - best) / (LP prediction - best)
        ratio >= 0.5 -> mu / 2;   0 < ratio < 0.5 -> keep;   total <= best -> 2 mu
    first round of a child:            total below the parent's bound -> 2 mu
mu stays in [MU_MIN, MU_MAX]; a child starts from its parent's last mu.
"""
import csv
import json
import time
from pathlib import Path

import pyomo.environ as pyo

from NSPLIB.src.instances.EDUnits_nocp_rcf6 import EDUnits_nocp_rcf6 as c

SCALE = 1e4             # cost units per unit of weight
THETA_MAX = 20.0        # fixed limit on every weight
MU_MIN, MU_MAX = 0.125, 64.0
S = c.UNITS
P = list(range(2 * len(c.Y)))             # beta (6) then gamma (6)
ZERO = {s: [0.0] * len(P) for s in S}
INF = float('inf')


class HsFit:
    def __init__(self, feed, root, out, sub=300, rounds=10, child_rounds=2, mu0=2.0, full_nodes=10 ** 9):
        self.feed, self.root, self.sub, self.rounds, self.mu0 = feed, root, sub, rounds, mu0
        self.child_rounds = child_rounds         # rounds of every node after the root
        self.mu = {}                             # node -> last mu
        self.acc = {}                            # node -> accepted weights (bound not below the parent's)
        self.full_nodes = full_nodes             # nodes with index >= full_nodes: 1 solve, then 1 refit for the children
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.pool = []
        self.csv = self.out / 'rounds.csv'
        if not self.csv.exists():
            self.csv.write_text(','.join(
                ['node', 'parent', 'round', 'lb1', 'lb2', 'lb3', 'total', 'best_in_node', 'lp_predicted',
                 'mu', 'term1', 'term2', 'term3', 'sec1', 'sec2', 'sec3', 'points_in_box', 'lp_sec_after']) + '\n')

    # ---------------------------------------------------------------- features, solves
    def features(self, y):
        u = [(y[k] - self.root[k][0]) / (self.root[k][1] - self.root[k][0]) for k in c.Y]
        return u + [v * v for v in u]

    def solve_scenario(self, s, box, theta):
        m = c.scenario_model(s, box, self.feed, hs=False)
        phi = self.features({k: m.y[k] for k in c.Y})
        h = {t: SCALE * sum(theta[t][p] * phi[p] for p in P) for t in S}
        m.obj.deactivate()
        m.obj_fit = pyo.Objective(expr=m.cost + sum(h.values()) / len(S) - h[s])
        opt = pyo.SolverFactory('baron')
        opt.options.update({'MaxTime': self.sub, 'EpsR': 2e-3, 'EpsA': 1e-6, 'FirstLoc': 0})
        t0 = time.time()
        try:
            res = opt.solve(m, load_solutions=False, timelimit=self.sub + 120)
        except Exception as e:                       # solver crashed or was killed: no bound
            wall = time.time() - t0
            print(f'    scenario {s}: solve failed ({type(e).__name__}) {wall:5.0f}s', flush=True)
            return -INF, None, 'failed', wall
        wall = time.time() - t0
        term = str(res.solver.termination_condition)
        lb = res.problem.lower_bound
        if term in ('infeasible', 'infeasibleOrUnbounded'):
            lb = INF
        elif lb is None:
            lb = -INF
        point = None
        try:
            m.solutions.load_from(res)
            y = {k: pyo.value(m.y[k]) for k in c.Y}
            if all(box[k][0] - 1e-6 <= y[k] <= box[k][1] + 1e-6 for k in c.Y):
                point = {'s': s, 'y': y, 'f': pyo.value(m.cost)}
        except Exception:                            # no feasible point found
            pass
        print(f'    scenario {s}: bound {lb:11.1f}  {term:13s} {wall:5.0f}s', flush=True)
        return lb, point, term, wall

    # ---------------------------------------------------------------- the LP
    def points_in(self, box):
        return [k for k in self.pool
                if all(box[n][0] - 1e-6 <= k['y'][n] <= box[n][1] + 1e-6 for n in c.Y)]

    def fit(self, pts, centre, mu):
        """max sum tau_s - mu/2 |theta - centre|^2,  tau_s <= f_k + a_s(y_k; theta) for every stored point k in the box.
        Returns the weights and sum tau_s (the predicted bound, without the penalty)."""
        m = pyo.ConcreteModel()
        m.th = pyo.Var(S, P, bounds=(-THETA_MAX, THETA_MAX), initialize=lambda _, s, p: centre[s][p])
        m.tau = pyo.Var(S, bounds=(-1e3, 1e3))                    # in units of SCALE
        m.con = pyo.ConstraintList()
        for k in pts:
            s, phi = k['s'], self.features(k['y'])
            m.con.add(m.tau[s] <= k['f'] / SCALE
                      + sum((sum(m.th[t, p] for t in S) / len(S) - m.th[s, p]) * phi[p] for p in P))
        for p in P:       # adding one function to every h_s changes nothing: remove that freedom
            m.con.add(sum(m.th[s, p] for s in S) == 0)
        m.obj = pyo.Objective(expr=sum(m.tau[s] for s in S)
                              - 0.5 * mu * sum((m.th[s, p] - centre[s][p]) ** 2 for s in S for p in P),
                              sense=pyo.maximize)
        try:
            pyo.SolverFactory('baron').solve(m)
            theta = {s: [pyo.value(m.th[s, p]) for p in P] for s in S}
            return theta, SCALE * sum(pyo.value(m.tau[s]) for s in S)
        except Exception as e:
            print(f'    LP failed ({type(e).__name__}); weights unchanged', flush=True)
            return centre, None

    # ---------------------------------------------------------------- one first-stage node
    def run_node(self, node, parent, box, theta0, parent_lbd):
        theta, centre, predicted = theta0, theta0, None
        best, best_theta, best_round, mu = -INF, theta0, 0, self.mu.get(parent, self.mu0)
        total_wall = 0.0
        late = node >= self.full_nodes
        rounds = self.rounds if node == 0 else 1 if late else self.child_rounds
        child_theta = None
        for r in range(1, rounds + 1):
            print(f'node {node} round {r}', flush=True)
            lbs, terms, times = [], [], []
            for s in S:
                lb, point, term, wall = self.solve_scenario(s, box, theta)
                lbs.append(lb); terms.append(term); times.append(wall)
                if point:
                    self.pool.append(point)
            total = INF if INF in lbs else sum(lbs)
            total_wall += sum(times)
            improved = total > best
            if r > 1:                                # step control: actual gain against predicted gain
                if not improved:
                    mu = min(2 * mu, MU_MAX)
                elif predicted is not None and total - best >= 0.5 * (predicted - best):
                    mu = max(mu / 2, MU_MIN)
            elif total < parent_lbd:                 # the weights handed down did worse than the parent
                mu = min(2 * mu, MU_MAX)
            if improved:
                best, best_theta, best_round, centre = total, theta, r, theta
            n_in = len(self.points_in(box))
            row = {'node': node, 'parent': parent, 'round': r, 'box': box, 'lb': lbs, 'total': total,
                   'best_in_node': best, 'lp_predicted': predicted, 'mu': mu, 'terms': terms,
                   'sec': times, 'points_in_box': n_in, 'theta': theta, 'lp_sec': None}
            lp_sec = None
            stop = total == INF
            if (r < rounds or late) and not stop:
                pts = self.points_in(box)
                if {k['s'] for k in pts} != set(S):  # a scenario has no stored point in this box
                    print('    a scenario has no stored point in the box: no refit', flush=True)
                    stop = True
                else:
                    if late and total < parent_lbd:   # update worse than the parent: discard it, refit from the accepted weights
                        centre = self.acc.get(parent, theta0)
                        print('    bound below the parent: weight update discarded', flush=True)
                    t0 = time.time()
                    theta, predicted = self.fit(pts, centre, mu)
                    lp_sec = time.time() - t0
                    row['lp_sec'] = lp_sec
                    if late: child_theta = theta     # refit weights, passed to the children, not solved here
            self._write_round(row)
            print(f'  node {node} round {r}: bound {total:11.1f}  best in node {best:11.1f}'
                  f'  mu {mu:g}  points in box {n_in}', flush=True)
            if stop:
                break
        node_lbd = max(best, parent_lbd)
        accepted = best >= parent_lbd           # else this node's weights are discarded: keep the parent's accepted ones
        acc_theta = best_theta if accepted else self.acc.get(parent, theta0)
        self.acc[node] = acc_theta
        self.mu[node] = mu
        if not late and child_theta is None: child_theta = acc_theta
        with open(self.out / 'nodes.jsonl', 'a') as f:
            f.write(json.dumps({'node': node, 'parent': parent, 'box': box, 'parent_lbd': parent_lbd,
                                'best_round_total': best, 'best_round': best_round, 'node_lbd': node_lbd,
                                'theta': best_theta, 'solve_sec': total_wall}) + '\n')
        (self.out / 'pool.json').write_text(json.dumps(self.pool))
        return best, (child_theta if child_theta is not None else acc_theta), node_lbd, total_wall

    def _write_round(self, row):
        with open(self.out / 'rounds.jsonl', 'a') as f:
            f.write(json.dumps(row) + '\n')
        with open(self.csv, 'a', newline='') as f:
            csv.writer(f).writerow([row['node'], row['parent'], row['round'], *row['lb'], row['total'],
                                    row['best_in_node'], row['lp_predicted'], row['mu'], *row['terms'],
                                    *[round(x, 1) for x in row['sec']], row['points_in_box'],
                                    row['lp_sec']])
