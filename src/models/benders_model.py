"""
Benders decomposition for two-stage nonconvex problems, with every problem
(master, subproblems, auxiliary problems) solved by a global solver.

Iteration k, at the master point y^k (y^0 = box midpoint):

1. Subproblem, per scenario s:     Q_s(y^k) = min f_s(x, y)  s.t. g_s,  y = y^k

2a. Infeasible -> nearest feasible point:
        d* = min ||y - y^k||^2   s.t. g_s,  y in Y
    feasibility cut in the master:   ||y - y^k||^2 >= d*

2b. Feasible -> penalized subproblem (y free):
        L_s = min f_s(x, y) + rho ||(y - y^k) / w||_1   s.t. g_s,  y in Y
    optimality cut in the master:    eta_s >= L_s - rho ||(y - y^k) / w||_1
    w is the width of the y box.  The cut is valid for every rho >= 0; rho is
    increased until L_s reaches Q_s(y^k), so that the cut is tight at y^k.

3. Master:  min sum_s eta_s  over y in Y, the first-stage constraints and all
   cuts.  Its lower bound is the Benders LBD and its solution is y^{k+1}.
   sum_s Q_s(y^k) is an upper bound when every scenario is feasible.

The right-hand sides L_s and d* are always the solver's LOWER bounds, so the
cuts stay valid even if a solve stops at its time limit.
Only minimization is supported.
"""
import logging
from time import perf_counter

from pyomo.environ import (ConcreteModel, Var, VarList, Param, Constraint,
                           ConstraintList, Objective, value, minimize)
from pyomo.core.expr.visitor import replace_expressions
from pyomo.contrib.solver.common.util import NoFeasibleSolutionError

from src.utility.solvers import Solver
from .cz_model import CaoZavalaModel

logging.getLogger('pyomo.core').setLevel(logging.CRITICAL)

_HUGE = 1e49   # BARON reports +-1e51 / +-1e52 when it has no bound


class BendersAlgo:

    def __init__(self, sto_m, solver='baron'):
        if sto_m.obj_sense == -1:
            raise ValueError("BendersAlgo only supports minimization")

        # keep sto_m alive: the subproblems use Params owned by its original
        # Pyomo model, which the BARON writer cannot export once it is collected
        self.sto_m = sto_m
        self.model = CaoZavalaModel.from_sto_m(sto_m)
        self.model.build()
        self.scenarios = list(self.model.scenarios)
        self.y_set = list(self.model.y_set)
        self.solver = Solver(solver)

        self.y_bound = {i: tuple(self.model.y_bound[i]) for i in self.y_set}
        for i, (lb, ub) in self.y_bound.items():
            if lb is None or ub is None:
                raise ValueError(f"y[{i}] needs finite bounds")
        self.width = {i: max(ub - lb, 1e-8) for i, (lb, ub) in self.y_bound.items()}

        base = self.model.aux_models['lbd']
        self.sub = {s: base[s].clone() for s in self.scenarios}
        self.pen = {s: self._build_penalized(base[s].clone()) for s in self.scenarios}
        self.feas = {s: self._build_nearest(base[s].clone()) for s in self.scenarios}
        self.wait_and_see = {s: base[s] for s in self.scenarios}
        self.master = self._build_master()

        self.lbd = -float('inf')
        self.ubd = float('inf')
        self.best_y = None
        self.history = []
        self.n_solves = 0

    # ---------------------------------------------------------------- builders
    def _build_penalized(self, m):
        m.yk = Param(self.y_set, initialize=0.0, mutable=True)
        m.rho = Param(initialize=0.0, mutable=True)
        m.d = Var(self.y_set, bounds=(0, 1))
        m.d_pos = Constraint(self.y_set, rule=lambda m, i: m.d[i] >= (m.y[i] - m.yk[i]) / self.width[i])
        m.d_neg = Constraint(self.y_set, rule=lambda m, i: m.d[i] >= (m.yk[i] - m.y[i]) / self.width[i])
        f = m.obj.expr
        m.del_component(m.obj)
        m.obj = Objective(expr=f + m.rho * sum(m.d[i] for i in self.y_set), sense=minimize)
        return m

    def _build_nearest(self, m):
        m.yk = Param(self.y_set, initialize=0.0, mutable=True)
        m.del_component(m.obj)
        m.obj = Objective(expr=sum((m.y[i] - m.yk[i]) ** 2 for i in self.y_set), sense=minimize)
        return m

    def _build_master(self):
        origin = self.model.origin_model
        m = ConcreteModel()
        m.y = Var(self.y_set, bounds=self.y_bound, within=self.model.y_domain)
        m.eta = Var(self.scenarios, initialize=0.0)
        # d_i = |y_i - y_i^k| / w_i, one set per iteration that has optimality cuts
        m.d = VarList(bounds=(0, 1))
        m.abs_cons = ConstraintList()
        m.opt_cuts = ConstraintList()
        m.feas_cuts = ConstraintList()
        m.first_stage = ConstraintList()
        if self.model.con_stage_1:
            for con in self.model.con_stage_1:
                m.first_stage.add(con(m))
        elif self.model.con_stage_1_expr:
            var_map = {id(origin.y[i]): m.y[i] for i in self.y_set}
            for con in self.model.con_stage_1_expr:
                m.first_stage.add(replace_expressions(con, var_map))
        m.obj = Objective(expr=sum(m.eta[s] for s in self.scenarios), sense=minimize)
        return m

    # ----------------------------------------------------------------- solving
    def _solve(self, m):
        """Return (lower bound, upper bound). (inf, inf) if proven infeasible."""
        self.n_solves += 1
        try:
            res = self.solver.solve(m, **self._solver_kw)
        except NoFeasibleSolutionError:
            return float('inf'), float('inf')
        term = str(res.solver.termination_condition).lower()
        if 'infeasible' in term:
            return float('inf'), float('inf')
        lb = res['Problem'][0]['Lower bound']
        ub = res['Problem'][0]['Upper bound']
        lb = -float('inf') if lb is None or abs(lb) > _HUGE else lb
        ub = float('inf') if ub is None or abs(ub) > _HUGE else ub
        return lb, ub

    def _fix_y(self, m, yk):
        for i in self.y_set:
            m.y[i].setlb(yk[i])
            m.y[i].setub(yk[i])
            m.y[i].set_value(yk[i], skip_validation=True)

    def _set_yk(self, m, yk):
        for i in self.y_set:
            m.yk[i] = yk[i]

    # -------------------------------------------------------------------- cuts
    def _feasibility_cut(self, s, yk):
        """Return d* = squared distance to the nearest feasible y of scenario s."""
        m = self.feas[s]
        self._set_yk(m, yk)
        d_star, _ = self._solve(m)
        if d_star == float('inf'):
            return d_star
        self.master.feas_cuts.add(
            sum((self.master.y[i] - yk[i]) ** 2 for i in self.y_set) >= d_star)
        return d_star

    def _master_distance(self, yk):
        """New master variables d_i = |y_i - y_i^k| / w_i."""
        d = {}
        for i in self.y_set:
            d[i] = self.master.d.add()
            # the master only gains from a larger d, so <= gives d = |.|
            self.master.abs_cons.add(
                d[i] ** 2 <= ((self.master.y[i] - yk[i]) / self.width[i]) ** 2)
        return d

    def _optimality_cuts(self, s, yk, q_value, d, tol, max_rho_steps):
        """
        Raise rho until L_s reaches Q_s(y^k). Every solve gives a valid cut and
        no cut dominates another, so all of them are added. Returns (rho, L_s).

        A larger rho than needed makes the cut steep and useful only near y^k,
        so when the first try is already tight the next iteration starts lower.
        """
        m = self.pen[s]
        self._set_yk(m, yk)
        rho = first = self.rho[s]
        best = -float('inf')
        for _ in range(max_rho_steps):
            m.rho = rho
            L, _ub = self._solve(m)
            if abs(L) != float('inf'):
                self.master.opt_cuts.add(
                    self.master.eta[s] >= L - rho * sum(d[i] for i in self.y_set))
                best = max(best, L)
            if L >= q_value - tol * max(1.0, abs(q_value)):
                break
            rho *= 4.0
        self.rho[s] = min(rho, self.rho_max) if rho > first else rho / 2
        return rho, best

    # --------------------------------------------------------------- main loop
    def _initialize(self):
        """eta_s >= min f_s over the whole box, so the first master is bounded."""
        ws = {}
        for s in self.scenarios:
            lb, _ = self._solve(self.wait_and_see[s])
            if lb == float('inf'):
                return None
            if lb == -float('inf'):
                raise RuntimeError(f"no finite lower bound for scenario {s}")
            ws[s] = lb
            self.master.eta[s].setlb(lb)
        return ws

    def solve(self, max_iter=50, tol=1e-3, max_time=3600, rho_init=1.0, rho_max=1e12,
              max_rho_steps=12, verbose=True, **solver_kwargs):
        """
        Run Benders until (UBD - LBD) / max(1, |UBD|) <= tol, max_iter or max_time.

        solver_kwargs are passed to the solver (baron_maxtime, baron_epsr,
        baron_epsa, baron_feastol). Returns a dict with status, lbd, ubd, best_y
        and the iteration history.
        """
        self._solver_kw = solver_kwargs
        self.rho_max = rho_max
        t0 = perf_counter()

        ws = self._initialize()
        if ws is None:
            return self._result('infeasible', t0)
        self.lbd = sum(ws.values())
        self.rho = {s: rho_init for s in self.scenarios}
        yk = {i: 0.5 * (lb + ub) for i, (lb, ub) in self.y_bound.items()}
        for i in self.y_set:
            if not self.master.y[i].is_continuous():
                yk[i] = float(round(yk[i]))

        status = 'max_iter'
        for k in range(max_iter):
            q, infeasible, dist = {}, [], {}
            for s in self.scenarios:
                m = self.sub[s]
                self._fix_y(m, yk)
                lb, ub = self._solve(m)
                if lb == float('inf'):
                    infeasible.append(s)
                else:
                    q[s] = ub

            for s in infeasible:
                dist[s] = self._feasibility_cut(s, yk)
                if dist[s] == float('inf'):
                    return self._result('infeasible', t0)

            if not infeasible and sum(q.values()) < self.ubd:
                self.ubd = sum(q.values())
                self.best_y = dict(yk)

            feasible = [s for s in q if q[s] < float('inf')]
            tight = {}
            if feasible:
                d = self._master_distance(yk)
                for s in feasible:
                    rho, L = self._optimality_cuts(s, yk, q[s], d, tol / 10, max_rho_steps)
                    tight[s] = (rho, q[s] - L)

            master_lb, _ = self._solve(self.master)
            if master_lb == float('inf'):
                status = 'infeasible' if self.best_y is None else 'master_infeasible'
                break
            self.lbd = max(self.lbd, master_lb)

            gap = (self.ubd - self.lbd) / max(1.0, abs(self.ubd)) if self.ubd < float('inf') else float('inf')
            self.history.append({
                'iter': k, 'y': dict(yk), 'infeasible': list(infeasible), 'dist2': dist,
                'q': q, 'cut_rho_shortfall': tight, 'lbd': self.lbd, 'ubd': self.ubd,
                'n_solves': self.n_solves, 'time': perf_counter() - t0})
            if verbose:
                note = f"{len(infeasible)} infeasible" if infeasible else f"sum Q = {sum(q.values()):.6g}"
                print(f"iter {k:3d} | {note:<24} | LBD {self.lbd:14.6g} | UBD {self.ubd:14.6g} "
                      f"| gap {gap:9.3g} | solves {self.n_solves}", flush=True)

            if gap <= tol:
                status = 'optimal'
                break
            if perf_counter() - t0 > max_time:
                status = 'max_time'
                break

            y_next = self._master_point()
            if infeasible and all(abs(y_next[i] - yk[i]) <= 1e-7 * self.width[i] for i in self.y_set):
                # the feasibility cut is too weak to move the master any further
                status = 'stalled'
                break
            yk = y_next

        return self._result(status, t0)

    def _master_point(self):
        y = {}
        for i in self.y_set:
            lb, ub = self.y_bound[i]
            y[i] = min(max(value(self.master.y[i]), lb), ub)
        return y

    def _result(self, status, t0):
        return {'status': status, 'lbd': self.lbd, 'ubd': self.ubd, 'best_y': self.best_y,
                'iterations': len(self.history), 'n_solves': self.n_solves,
                'wall_time_s': perf_counter() - t0, 'history': self.history}
