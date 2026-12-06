"""
Scenario-wise optimization based bound tightening (OBBT) of the first-stage
variables.

For every scenario s, each first-stage variable y_i is minimized and maximized
subject to the constraints of scenario s only (first-stage constraints plus the
second-stage constraints of s). No objective cutoff is used. A first-stage point
must be feasible for every scenario, so the new interval of y_i is the
intersection of the intervals from all scenarios.

The full-space version in bound_tighten.py is a separate algorithm.
"""
import logging
import math
from time import perf_counter

from pyomo.environ import Objective, SolverFactory, minimize, maximize
from pyomo.opt import TerminationCondition

from src.models.bb_node import BranchBoundNode
from src.models.decomp_model import DecompModel

logger = logging.getLogger('solve.SBBlog')

# bounds at least this large are solver placeholders, not real bounds
_NO_BOUND = 1e20


class ScenarioBoundTightenAlgo:
    """Scenario-wise OBBT on the first-stage variables, solved serially by BARON.

    Only the dual (relaxation) bound of each solve is used, so the result stays
    valid when a solve stops at the time limit.

    Args:
        model (DecompModel): A built model with scenario subproblems in
            aux_models['lbd'] (CaoZavalaModel).
        rounds (int): Maximum number of passes. Every pass starts from the box
            intersected in the previous one. Stops early if nothing changes.
        max_time (float): BARON time limit per solve, in seconds.
        feas_tol (float): BARON absolute constraint feasibility tolerance. New
            bounds are also relaxed outwards by this amount.
        opt_tol (float): BARON absolute and relative optimality tolerance.
    """

    def __init__(self, model: DecompModel, rounds: int = 1, max_time: float = 60,
                 feas_tol: float = 1e-6, opt_tol: float = 1e-6):

        if 'lbd' not in model.aux_models:
            raise ValueError("Scenario OBBT needs the scenario subproblems of a "
                             "built CaoZavalaModel.")
        if rounds < 1:
            raise ValueError("rounds must be at least 1.")

        self.model = model
        self.rounds = rounds
        self.feas_tol = feas_tol

        self.solver = SolverFactory('baron')
        self.solver.options['MaxTime'] = max_time
        self.solver.options['AbsConFeasTol'] = feas_tol
        self.solver.options['EpsA'] = opt_tol
        self.solver.options['EpsR'] = opt_tol

        # results of the last call of tighten_bound
        self.cpu_time = 0
        self.wall_time = 0
        self.reduction = {}  # y index -> percentage of the width removed
        self.solve_count = 0
        self.limit_count = 0  # solves stopped by a limit, dual bound still used
        self.failed_count = 0  # solves without a usable bound, old bound kept

    def tighten_bound(self, node: BranchBoundNode, **kwargs):
        """
        Tighten the bound of all first-stage variables in the node and log the
        reduction of each variable and the wall time.

        Args:
            node (BranchBoundNode): The node to be tightened.

        Raises:
            RuntimeError: If the node is proven infeasible.
        """

        start = perf_counter()
        self.cpu_time = 0
        self.solve_count = 0
        self.limit_count = 0
        self.failed_count = 0

        old_bound = {k: list(v) for k, v in node.bound.items()}
        bound = {k: list(v) for k, v in node.bound.items()}

        rounds_done = 0
        for _ in range(self.rounds):
            new_bound = self._one_pass(node, bound, tee=kwargs.get('tee', False))
            rounds_done += 1
            changed = new_bound != bound
            bound = new_bound
            if not changed:
                break

        node.update_bound(bound)
        self.model.update_y_bound_aux(node.bound)

        self.wall_time = perf_counter() - start
        self._report(old_bound, bound, rounds_done)

    def _one_pass(self, node, bound, tee=False):
        """Solve all scenarios on the same box and intersect their intervals."""

        self.model.update_y_bound_aux(bound)
        new_bound = {k: list(v) for k, v in bound.items()}

        for s in self.model.scenarios:
            m = self.model.aux_models['lbd'][s]
            m.obj.deactivate()
            try:
                for y_idx in self.model.y_set:
                    # nothing to tighten
                    if bound[y_idx][0] == bound[y_idx][1]:
                        continue

                    lb = self._solve_one(node, m, s, y_idx, minimize, tee)
                    ub = self._solve_one(node, m, s, y_idx, maximize, tee)

                    if m.y[y_idx].is_integer() or m.y[y_idx].is_binary():
                        lb = None if lb is None else math.ceil(lb - 1e-5)
                        ub = None if ub is None else math.floor(ub + 1e-5)
                    else:
                        lb = None if lb is None else lb - self.feas_tol
                        ub = None if ub is None else ub + self.feas_tol

                    # intersection over the scenarios
                    if lb is not None:
                        new_bound[y_idx][0] = max(new_bound[y_idx][0], lb)
                    if ub is not None:
                        new_bound[y_idx][1] = min(new_bound[y_idx][1], ub)

                    if new_bound[y_idx][0] > new_bound[y_idx][1]:
                        raise RuntimeError(
                            f"Scenario OBBT: empty intersection for {y_idx} after "
                            f"scenario {s}, the node is infeasible.")
            finally:
                m.obj.activate()
                self._reset_values(m, s)

        return new_bound

    def _solve_one(self, node, m, s, y_idx, sense, tee):
        """
        Minimize or maximize one first-stage variable in one scenario.

        Returns:
            float: The dual bound, or None if no usable bound is available.
        """

        self._reset_values(m, s)
        m._obbt_obj = Objective(expr=m.y[y_idx], sense=sense)
        try:
            results = self.solver.solve(m, tee=tee, load_solutions=False)
        except Exception as e:
            logger.warning(f"Scenario OBBT: solve failed (scenario {s}, {y_idx}): {e}")
            results = None
        finally:
            m.del_component('_obbt_obj')
        self.solve_count += 1

        if results is None:
            self.failed_count += 1
            return None

        cpu = getattr(results.solver, 'time', None)
        if not isinstance(cpu, (int, float)):
            cpu = results.problem[0].get('Cpu time', 0)
            cpu = getattr(cpu, 'value', cpu)
        if isinstance(cpu, (int, float)):
            self.cpu_time += cpu
            node.add_time('bt', cpu)

        condition = results.solver.termination_condition
        if condition == TerminationCondition.infeasible:
            raise RuntimeError(f"Scenario OBBT: scenario {s} is infeasible, "
                               "the node is infeasible.")
        if condition in (TerminationCondition.maxTimeLimit,
                         TerminationCondition.maxIterations):
            self.limit_count += 1
        elif condition != TerminationCondition.optimal:
            self.failed_count += 1
            return None

        # dual bound: lower bound when minimizing, upper bound when maximizing
        key = 'Lower bound' if sense == minimize else 'Upper bound'
        value = results.problem[0][key]
        value = getattr(value, 'value', value)
        if value is None or not math.isfinite(value) or abs(value) >= _NO_BOUND:
            self.failed_count += 1
            return None
        return float(value)

    def _reset_values(self, m, s):
        """Clear variable values so that BARON does not start from them."""
        for y_idx in self.model.y_set:
            m.y[y_idx].set_value(None)
        for x_idx in self.model.x_set:
            if not m.x[s, x_idx].fixed:
                m.x[s, x_idx].set_value(None)

    def _report(self, old_bound, new_bound, rounds_done):

        self.reduction = {}
        n_y = len(self.model.y_set)
        logger.info(f"Scenario OBBT: {len(self.model.scenarios)} scenarios x {n_y} "
                    f"first-stage variables, {rounds_done} pass(es), "
                    f"{self.solve_count} solves ({self.limit_count} hit a limit, "
                    f"{self.failed_count} failed), wall time {self.wall_time:.2f} s")

        width = max(len(str(k)) for k in self.model.y_set)
        width = max(width, len('variable'))
        logger.info(f"  {'variable':<{width}}  {'before':^26}  {'after':^26}  reduced")
        for y_idx in self.model.y_set:
            lo, hi = old_bound[y_idx]
            new_lo, new_hi = new_bound[y_idx]
            before = f"[{lo:.6g}, {hi:.6g}]"
            after = f"[{new_lo:.6g}, {new_hi:.6g}]"
            if hi > lo:
                self.reduction[y_idx] = 100 * (1 - (new_hi - new_lo) / (hi - lo))
                percent = f"{self.reduction[y_idx]:6.2f}%"
            else:
                percent = "  fixed"
            logger.info(f"  {str(y_idx):<{width}}  {before:^26}  {after:^26}  {percent}")
