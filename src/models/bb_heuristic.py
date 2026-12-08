"""
This module contains code to implement the basic version of optimization based bound tightening (OBBT) algorithm.
For every first stage variable, it will call the solver twice to find the lower and upper bounds through setting objective to maximize and minimize the first stage variable
"""
# import src.models.bb_node as bb_node
# import src.models.decomp_model as decomp_model
# from src.utility.solvers import Solver
import logging,logging.config
from pathlib import Path
logging.config.fileConfig(str(Path(__file__).parent.parent)+'/config.ini', disable_existing_loggers=False)
logger_sbb = logging.getLogger('solve.SBBlog')
from pyomo.environ import Objective, value
from time import perf_counter


class bb_heuristic:
    """A naive OBBT algorithm.
    Args:
        model (DecompModel): The decomposition model.
        solver (Solver): The solver to be used.
    """


    def __init__(self, model, solver):

        self.model = model
        self.solver = solver
        # time of the last strong_branching call (reporting only)
        self.sb_wall_time = 0.
        self.sb_solver_time = 0.

    def _solve_scenario(self, s, aux_model):
        """Solve one scenario subproblem from a cold start and add its time."""
        # clear values so that BARON does not start from the last solution
        # (same as calc_lbd); fixed variables keep their values
        for i in self.model.y_set:
            if not aux_model.y[i].fixed:
                aux_model.y[i].set_value(None)
        for i in self.model.x_set:
            if not aux_model.x[s, i].fixed:
                aux_model.x[s, i].set_value(None)
        results = self.solver.solve(aux_model) # type: ignore
        try:
            self.sb_solver_time += results.solver.time
        except Exception:
            try:
                self.sb_solver_time += results["Timing info"]["wall_time"]
            except Exception:
                pass
        return results

    def strong_branching(self, node,given_ubd):
        """
        Strong branching on all first stage variables in the node.

        Args:
            node (BranchBoundNode): The node to be tightened.
            given_ubd (float): The given upper bound to compare with.

        """
        logger_sbb.info("Strong branching...")
        start = perf_counter()
        self.sb_solver_time = 0.

        old_lbd=node.lbd
        iterator=0

        while iterator<len(node.bound):
            print("Variable index:", iterator)
            y_idx=list(node.bound.keys())[iterator]
            # a fixed variable cannot be branched on (same threshold as get_branching_idx)
            if node.bound[y_idx][1] - node.bound[y_idx][0] < 1e-5:
                iterator+=1
                continue
            left_improve=0
            right_improve=0
            left_y_bound = node.bound.copy()
            right_y_bound = node.bound.copy()
            left_y_bound[y_idx] = (node.bound[y_idx][0], (node.bound[y_idx][0]+node.bound[y_idx][1])/2)
            right_y_bound[y_idx] = ((node.bound[y_idx][0]+node.bound[y_idx][1])/2, node.bound[y_idx][1])
            range=(node.bound[y_idx][1]-node.bound[y_idx][0])/2
            # left_improve
            self.model.update_y_bound(left_y_bound)
    
            for s, aux_model in self.model.aux_models["lbd"].items():
                results=self._solve_scenario(s, aux_model)
                if results["Problem"][0]["Upper bound"]==1e+51:
                    left_improve+=float("inf")
                else:
                    left_improve += results["problem"][0]['Lower bound']
 
            self.model.update_y_bound(right_y_bound)
            # right_improve

            for s, aux_model in self.model.aux_models["lbd"].items():
                results=self._solve_scenario(s, aux_model)
                if results["Problem"][0]["Upper bound"]==1e+51:
                    right_improve+=float("inf")
                else:
                    right_improve += results["problem"][0]['Lower bound']
  
            
            left_improve = left_improve-old_lbd
            right_improve = right_improve - old_lbd
            if left_improve<0:
                left_improve=0
            if right_improve<0:
                right_improve=0
            if left_improve == float("inf"):
                if right_improve == float("inf"):
                    raise Exception("Both left and right improve are inf, something is wrong with the model or solver")
                if right_improve<1e-4:
                    node.bound[y_idx]=right_y_bound[y_idx]
                    continue
                else:
                    # infeasible side: gain UBD - LBD
                    left_improve=(given_ubd-old_lbd)
                    node.bound[y_idx] = right_y_bound[y_idx]
            if right_improve == float("inf"):
                if left_improve<1e-4:
                    node.bound[y_idx] = left_y_bound[y_idx]
                    continue
                else:
                    # infeasible side: gain UBD - LBD
                    right_improve = (given_ubd-old_lbd)
                    node.bound[y_idx] = left_y_bound[y_idx]

            if left_improve==float("inf") or right_improve==float("inf"):
                raise Exception("Both left and right improve are inf, something is wrong with the model or solver")

            # divide both gains once by W, the width that was split (2*range),
            # also when node.bound was just shrunk to one half above
            self.update_weight(left_improve,right_improve,y_idx,node,width=2*range)
            iterator+=1
        self.sb_wall_time = perf_counter() - start
        logger_sbb.info("Strong branching ended...")
        logger_sbb.info(f"\tStrong branching time: wall {self.sb_wall_time:.2f} s, "
                        f"solver {self.sb_solver_time:.2f} s (not in total CPU time)")
        for y_idx in node.bound:
            print("After Node bound on", y_idx, ":", node.bound[y_idx][0], node.bound[y_idx][1])
        return node
    def update_weight(self,left_improve,right_improve,y_idx,node,width=None):
        """Append one observation (improvement per unit width) to node's history.

        width is the width of y_idx in the node that was split; by default the
        width of y_idx in node itself (strong branching on the root).
        """
        if width is None:
            width = node.bound[y_idx][1] - node.bound[y_idx][0]
        node.weights[y_idx]["left"].append(left_improve / width)
        node.weights[y_idx]["right"].append(right_improve / width)

    def get_branching_idx(self,node):
        score=[]
        for y_idx in node.bound:
            if node.bound[y_idx][1] - node.bound[y_idx][0] < 1e-5:
                score.append(0)
                continue
            if not node.weights[y_idx]["left"] or not node.weights[y_idx]["right"]:
                # no history for this variable yet
                score.append(0)
                continue
            left_avg=0
            right_avg=0
            for i in node.weights[y_idx]["left"]:
                if i!=float("inf"):
                    left_avg+=i
            for i in node.weights[y_idx]["right"]:
                if i!=float("inf"):
                    right_avg+=i
            left_avg=left_avg/len(node.weights[y_idx]["left"])* (node.bound[y_idx][1]-node.bound[y_idx][0])
            right_avg=right_avg/len(node.weights[y_idx]["right"])* (node.bound[y_idx][1]-node.bound[y_idx][0])
            if left_avg<right_avg:
                score.append(5.0/6.0*left_avg+1.0/6.0*right_avg)
            else:
                score.append(1.0/6.0*left_avg+5.0/6.0*right_avg)
        # no variable has a positive score: let the caller choose (largest width),
        # rather than taking the first variable, which may be (almost) fixed
        if max(score) <= 0:
            return None
        # get the index with max average improve
        branching_idx=list(node.bound.keys())[score.index(max(score))]
        return branching_idx