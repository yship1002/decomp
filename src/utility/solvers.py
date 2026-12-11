"""
The auxiliary script for providing default solver settings.

Links for Gurobi configuration:
    MIPGap: https://www.gurobi.com/documentation/10.0/refman/mipgap2.html
"""
from abc import ABC, abstractmethod
from pyomo.environ import SolverFactory
import logging
from src.utility.types import PyomoModel
import time
from pathlib import Path

# get pyomo (root) logger
_logger = logging.getLogger('pyomo')
_logger.addHandler(logging.FileHandler(str(Path(__file__).parent.parent)+'/solve.log'))
_logger.setLevel(logging.INFO)


class Solver:
    """
    A wrapper class for solvers.
    """

    def __init__(self, name: str):

        if name.lower() == 'baron':
            self._solver = BaronSolver()
        elif name.lower() == 'scip':
            self._solver = ScipSolver()
        else:  # assume is gurobi
            self._solver = GurobiSolver()

    def solve(self, model: PyomoModel, **kwargs):
        return self._solver.solve(model, **kwargs)


class _Solver(ABC):
    """
    A base class for solvers with predefined specs.
    """

    def __init__(self):

        self.spec = {
            'tee': False,
            'keepfiles': False,
            'options': {}
        }

    @abstractmethod
    def solve(self, model: PyomoModel, **kwargs):
        pass


class GurobiSolver(_Solver):

    def __init__(self):
        super().__init__()
        # from pyomo.contrib.solver.solvers.gurobi_direct_minlp import GurobiDirectMINLP
        self.solver = SolverFactory('gurobi_direct_minlp')

        self.spec['options'] = {
            # allow Gurobi to solve nonconvex MIQP problems
            'NonConvex': 2,
            'OutputFlag': 0,
            "LogToConsole": 0
        }

    def solve(self, model: PyomoModel, **kwargs):

        # copy the spec to avoid changing the default settings
        spec = self.spec.copy()

        # overwrite the default settings from imput
        spec['tee'] = kwargs.get('tee', spec['tee'])
        spec['keepfiles'] = kwargs.get('keepfiles', spec['keepfiles'])


        # tolerance setting
        self.solver.options['MIPGap'] =  1e-15

        # save log file
        # spec['logfile'] = './log/gurobi-' + time.strftime("%m-%d-%Y") +'.log'

        # solve the problem
        res = self.solver.solve(model, **spec)

        return res


class BaronSolver(_Solver):

    def __init__(self):
        super().__init__()

        self.solver = SolverFactory('baron')



    def solve(self, model: PyomoModel, **kwargs):

        # NOTE Weird things happen if the baron solver is called multiple times
        # without any options passed to it: the solver can get stuck in an
        # instance for a long time.

        # copy the spec to avoid changing the default settings
        spec = self.spec.copy()

        # overwrite the default settings from imput
        self.solver.options["FirstLoc"]=kwargs.get('first_loc', 0)
        
        self.solver.options['MaxTime'] = kwargs.get('baron_maxtime', 1000)
        # optional tolerances; only set when given so the old defaults stay unchanged
        if 'baron_epsr' in kwargs:
            self.solver.options['EpsR'] = kwargs['baron_epsr']
        if 'baron_epsa' in kwargs:
            self.solver.options['EpsA'] = kwargs['baron_epsa']
        if 'baron_feastol' in kwargs:
            self.solver.options['AbsConFeasTol'] = kwargs['baron_feastol']
        #self.solver.options["MDo"]=0 # marginal based range reduction
        #self.solver.options["LBTTDo"]=0 #linear feasibility based range reducion(poor man's LP)
        #self.solver.options["OBTTDo"]=0 #optimality based range reduction default: 1
        #self.solver.options["PDo"]=0 # probing problems allowed ro redeuce variable bounds default：-2， 
        # self.solver.options["BrVarStra"]=0 # default branching variable strategy by baron
        #self.solver.options["BrPtStra"]=2 # midpoint branch

        # save log file
        #spec['logfile'] = './log/baron/' + time.strftime("%H-%M-%S-%m-%d-%Y") +'.log'

        # solve the problem
        res = self.solver.solve(model,tee=kwargs.get('tee', False),keepfiles=kwargs.get('keepfiles', False))

        # BARON bug (seen with 26.5.27 on ex844_cpp): when the incumbent is found in
        # preprocessing ("Best solution found at node: -1") BARON can report a point
        # outside the variable bounds, although its objective value and lower bound are
        # right. Detect it and re-solve once with LBTTDo = 0, which returns a valid
        # point; keep the better of the two certified lower bounds.
        if kwargs.get('baron_repair', True) and not self._point_ok(model, res):
            lb1 = res['Problem'][0]['Lower bound']
            self.solver.options['LBTTDo'] = 0
            self.solver.options['MaxTime'] = kwargs.get('baron_repair_maxtime', 30)
            res2 = self.solver.solve(model, tee=kwargs.get('tee', False), keepfiles=kwargs.get('keepfiles', False))
            del self.solver.options['LBTTDo']
            self.n_repaired += 1
            if not self._point_ok(model, res2):
                self.n_repair_failed += 1
                _logger.warning("BARON returned an out-of-bounds point and the LBTTDo=0 re-solve did not fix it")
            try:
                res2['Problem'][0]['Lower bound'] = max(lb1, res2['Problem'][0]['Lower bound'])
                res2.solver.time = (res.solver.time or 0) + (res2.solver.time or 0)
            except Exception:
                pass
            res = res2

        return res

    n_repaired = 0
    n_repair_failed = 0

    @staticmethod
    def _point_ok(model, res, tol=1e-5):
        """Loaded point inside the variable bounds and its objective matches BARON's upper bound."""
        from pyomo.environ import Var, Objective, value
        if 'infeasible' in str(res.solver.termination_condition):
            return True
        for v in model.component_data_objects(Var, active=True):
            if v.value is None:
                continue
            if (v.lb is not None and v.value < v.lb - tol * max(1, abs(v.lb))) or \
               (v.ub is not None and v.value > v.ub + tol * max(1, abs(v.ub))):
                return False
        try:
            ub = res['Problem'][0]['Upper bound']
            obj = value(next(model.component_data_objects(Objective, active=True)))
            if ub is not None and abs(ub) < 1e50 and abs(obj - ub) > 1e-4 * max(1, abs(ub)):
                return False
        except Exception:
            pass
        return True
class ScipSolver(_Solver):

    def __init__(self):
        super().__init__()

        self.solver = SolverFactory('scip')

    def solve(self, model: PyomoModel, **kwargs):

        # solve the problem
        spec = self.spec.copy()
        spec["options"]['heuristics/proximity/mingap']=kwargs.get('tol', 1e-2)
        res = self.solver.solve(model,**spec)

        return res
