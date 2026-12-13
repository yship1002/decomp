"""
ADMM multiplier generator for the Lagrangean lower bound.

Follows Multiplier_Notes.pdf (pp. 9, 24) and ADMM_implementation_spec.md:

    y_w+   in argmin_{y in Y}  f_w(x, y) + lam_w^T (y - ybar) + rho/2 ||y - ybar||^2
    ybar   = (1/S) sum_w y_w+
    lam_w  = lam_w + rho (y_w+ - ybar)        (then re-centre so sum_w lam_w = 0)

rho is per y component: either the scalar `rho`, or rho_i = rho0 / w_i^2 with
w_i the box width, i.e. a penalty rho0/2 ((y_i - ybar_i)/w_i)^2.

Stopping: n_iter iterations, or earlier (when tol is given) once both
    max_i   |ybar_i - ybar_i_prev| / w_i < tol      (consensus stopped moving)
    max_w,i |y_w,i+ - ybar_i|      / w_i < tol      (scenarios agree)
hold for `n_stable` consecutive iterations.

ADMM is used only to produce multipliers. Every multiplier it visits
(lam_0 = 0, lam_1, ..., lam_K) is then evaluated in the plain Lagrangean
subproblems (rho = 0, ybar = 0), which give the cuts for the Benders master,
exactly like SubgradientMethod does. The attributes multiplier_set,
obj_val_set, lbds and total_cpu_time mirror SubgradientMethod so that
BranchBoundNode.store_cuts works unchanged.

Sign: the Lagrangean subproblem objective is f_w + mu_w^T (y - consensus_y)
+ P/2 ||y - consensus_y||^2, so mu = lam, consensus_y = ybar, P = rho.
"""

from pyomo.environ import value
from pyomo.contrib.solver.common.util import NoFeasibleSolutionError


class ADMMMethod:

    def __init__(self, lag_models, y_set, solver, rho=10.0, rho0=None):
        self.models = lag_models
        self.scenarios = list(lag_models.keys())
        self._has_point = True
        self.y_set = list(y_set)
        self.solver = solver
        self.rho = rho               # turned into a dict over y_set in run()
        self.rho0 = rho0

        self.move_set = []           # relative ybar movement per iteration
        self.disagree_set = []       # relative max |y_w+ - ybar| per iteration
        self.no_point = []           # (iteration, scenario) solves that returned no point
        self.converged = False

        # ADMM trace
        self.admm_multipliers = []   # lam_0 .. lam_K
        self.ybar_set = []           # ybar_0 .. ybar_K
        self.y_plus_set = []         # y_w+ of iterations 1 .. K
        self.admm_lbd_set = []       # certified LBs of the penalized solves
        self.vu_cuts = []            # (scenario, Lb, lam_w, ybar, rho) per penalized solve
        self.closed_form_lbds = []   # notes' closed-form bound per iteration

        # plain Lagrangean evaluation (same meaning as in SubgradientMethod)
        self.multiplier_set = []
        self.obj_val_set = []
        self.lbds = []
        self.best_lbd = -float('inf')
        self.best_mu = None

        self.total_cpu_time = 0.0
        self.admm_cpu_time = 0.0
        self.lag_cpu_time = 0.0
        self.n_solves_admm = 0
        self.n_solves_lag = 0

    # ------------------------------------------------------------------ helpers
    def _set(self, mu, ybar, P):
        for s in self.scenarios:
            m = self.models[s]
            for i in self.y_set:
                m.P[i] = P[i] if isinstance(P, dict) else P
                m.mu[i] = mu[s][i]
                m.consensus_y[i] = ybar[i]

    def _solve_one(self, m, **kwargs):
        """Return (certified lower bound, cpu time); +inf lower bound if infeasible."""
        try:
            res = self.solver.solve(m, **kwargs)
        except NoFeasibleSolutionError:
            self._has_point = False
            return float('inf'), 0.0
        try:
            t = res["Timing info"]["gurobi_time"]
        except Exception:
            t = res.solver.time
        if 'infeasible' in str(res.solver.termination_condition):
            return float('inf'), t
        ub = res['Problem'][0]['Upper bound']
        self._has_point = ub is not None and abs(ub) < 1e49 and all(m.y[i].value is not None for i in self.y_set)
        return res['Problem'][0]['Lower bound'], t

    def _recentre(self, lam):
        S = len(self.scenarios)
        for i in self.y_set:
            avg = sum(lam[s][i] for s in self.scenarios) / S
            for s in self.scenarios:
                lam[s][i] -= avg
        return lam

    # --------------------------------------------------------------------- main
    def run(self, n_iter, y_bound, cut_type='plain', admm_tol=None, admm_n_stable=2, **kwargs):
        """
        Run at most n_iter ADMM iterations from ybar = box midpoint, lam = 0
        (exactly n_iter when admm_tol is None).

        cut_type='plain': afterwards evaluate the plain Lagrangean at every
            visited lam (lam_0 .. lam_n) -> linear cuts (multiplier_set / obj_val_set).
        cut_type='vu': no extra solves. Every penalized solve k (inputs lam_k, ybar_k,
            certified lower bound Lb_{w,k}) gives the notes' underestimator as a cut
                eta_w >= Lb_{w,k} - lam_{w,k}^T (y - ybar_k) - rho/2 ||y - ybar_k||^2
            stored in self.vu_cuts as (scenario, Lb, lam_w dict, ybar dict, rho).
            self.closed_form_lbds holds the notes' per-iteration bound
            sum_w Lb_{w,k} - (S rho / 2) D2_k for reference.

        Returns False if a scenario subproblem is infeasible (node infeasible).
        """
        lam = {s: {i: 0.0 for i in self.y_set} for s in self.scenarios}
        ybar = {i: 0.5 * (y_bound[i][0] + y_bound[i][1]) for i in self.y_set}
        self.admm_multipliers = [{s: dict(lam[s]) for s in self.scenarios}]
        self.ybar_set = [dict(ybar)]

        width = {i: (y_bound[i][1] - y_bound[i][0]) or 1.0 for i in self.y_set}
        if self.rho0 is not None:
            self.rho = {i: self.rho0 / width[i] ** 2 for i in self.y_set}
        else:
            self.rho = {i: self.rho for i in self.y_set}
        n_stable = 0

        # ---- ADMM iterations (penalized solves)
        for k in range(n_iter):
            self._set(lam, ybar, self.rho)
            y_plus, lb_k = {}, {}
            for s in self.scenarios:
                m = self.models[s]
                lb, t = self._solve_one(m, **kwargs)
                self.admm_cpu_time += t
                self.n_solves_admm += 1
                if lb == float('inf'):
                    self._set(lam, {i: 0.0 for i in self.y_set}, 0.0)
                    self.lbds = [float('inf')]
                    return False
                lb_k[s] = lb
                if self._has_point:
                    y_plus[s] = {i: value(m.y[i]) for i in self.y_set}
                else:   # solver stopped without a feasible point: reuse the last one
                    self.no_point.append((k + 1, s))
                    y_plus[s] = dict(self.y_plus_set[-1][s] if self.y_plus_set else ybar)
                # cut from this solve, paired with the lam_k, ybar_k it was solved with
                self.vu_cuts.append((s, lb, dict(lam[s]), dict(ybar), self.rho))

            D2 = sum(self.rho[i] / 2 * max((ybar[i] - y_bound[i][0]) ** 2, (y_bound[i][1] - ybar[i]) ** 2)
                     for i in self.y_set)
            self.closed_form_lbds.append(sum(lb_k.values()) - len(self.scenarios) * D2)

            S = len(self.scenarios)
            ybar_prev = ybar
            ybar = {i: sum(y_plus[s][i] for s in self.scenarios) / S for i in self.y_set}
            for s in self.scenarios:
                for i in self.y_set:
                    lam[s][i] += self.rho[i] * (y_plus[s][i] - ybar[i])
            lam = self._recentre(lam)

            self.y_plus_set.append(y_plus)
            self.admm_lbd_set.append(lb_k)
            self.admm_multipliers.append({s: dict(lam[s]) for s in self.scenarios})
            self.ybar_set.append(dict(ybar))
            move = max(abs(ybar[i] - ybar_prev[i]) / width[i] for i in self.y_set)
            disagree = max(abs(y_plus[s][i] - ybar[i]) / width[i] for s in self.scenarios for i in self.y_set)
            self.move_set.append(move)
            self.disagree_set.append(disagree)
            missing = [s for it, s in self.no_point if it == k + 1]
            print(f"ADMM iter {k + 1}: ybar move = {move:.4g}, disagreement = {disagree:.4g}, "
                  f"sum Lb = {sum(lb_k.values()):.6g}, no point: {missing}", flush=True)
            if admm_tol is not None:
                n_stable = n_stable + 1 if (move < admm_tol and disagree < admm_tol and not missing) else 0
                if n_stable >= admm_n_stable:
                    self.converged = True
                    break

        if cut_type == 'vu':
            self._set(lam, {i: 0.0 for i in self.y_set}, 0.0)   # leave models in plain-LG state
            self.lbds = [-float('inf'), max(self.closed_form_lbds)]
            self.total_cpu_time = self.admm_cpu_time
            return True

        # ---- plain Lagrangean at every visited multiplier (rho = 0, ybar = 0)
        zero = {i: 0.0 for i in self.y_set}
        self.lbds = [-float('inf')]
        for mu in self.admm_multipliers:
            self._set(mu, zero, 0.0)
            obj = {}
            for s in self.scenarios:
                lb, t = self._solve_one(self.models[s], **kwargs)
                self.lag_cpu_time += t
                self.n_solves_lag += 1
                obj[s] = lb
            self.multiplier_set.append(mu)
            self.obj_val_set.append(obj)
            total = sum(obj.values())
            self.lbds.append(total)
            if total > self.best_lbd:
                self.best_lbd, self.best_mu = total, mu
            print(f"Lagrangean at ADMM multiplier {len(self.multiplier_set) - 1}: {total}", flush=True)

        self.total_cpu_time = self.admm_cpu_time + self.lag_cpu_time
        return True
