"""
This module provides the stepsize updating rules for the subgradient method.

Currently only the colorTV rule is implemented.
"""

from abc import ABC, abstractmethod
from typing import List
from src.utility.types import Multiplier

class StepsizeRule(ABC):
    """The general class of stepsize rules for subgradient methods.
    """

    @abstractmethod
    def update_stepsize_factor(self):
        pass


class ColorTVRule(StepsizeRule):
    """The class specifying the ColorTV stepsize rule for subgradient methods.

    Reference: https://link.springer.com/article/10.1007/s12532-017-0120-7

    Attributes:
        c_g (int): The threshold for consecutive green iteration number.
        c_y (int): The threshold for consecutive yellow iteration number.
        c_r (int): The threshold for consecutive red iteration number.
        factor_0 (float): The initial step size factor.
        factor_min (float): The minimum step size factor.
        factors (List[float]): The list of step sizes factor.
        n_g (int): The consecutive green iteration number.
        n_y (int): The consecutive yellow iteration number.
        n_r (int): The consecutive red iteration number.
        tol (float): A tolerance parameter.
    """

    def __init__(self):

        # self.factor_0 = 0.001
        self.factor_0 = 0.00001 # this is the starting facotr for stepsize select a good one
        self.factors = [self.factor_0, ]

        self.tol = 1e-6

        self.c_g = 5
        self.c_y = 20
        self.c_r = 5

        self.n_g = 0
        self.n_y = 0
        self.n_r = 0

        self.factor_min = 1e-10

    def _reset(self):
        self.factors = [self.factor_0, ]

    def update_stepsize_factor(self, direction: Multiplier, subgradient: Multiplier, lbds: List[float], best_lbd: float):
        """Update the stepsize factor.

        NOTE the factor here correspond to beta in the article, instead of
        nu (the final stepsize).

        Args:
            direction (Multiplier): The direction vector (a linear combination
            of current subgradient and last direction).
            subgradient (Multiplier): The subgradient from the Lagrangean
            subproblems.
            lbds (List[float]): All the lower bounds.
            best_lbd (float): The best lower bound.

        Returns:
            float: The updated stepsize factor.
        """

        # get scenarios and y set
        scenarios = list(direction.keys())
        y_set = list(direction[scenarios[0]].keys())

        # calculate the improvement
        try:
            improve = lbds[-1] - lbds[-2]
        except:
            improve = abs(lbds[-1])

        # calculate the product of direction and subgradient
        # it is used to estimate "how successful a step is"
        product = 0
        for s in scenarios:
            for y_idx in y_set:
                product += direction[s][y_idx] * subgradient[s][y_idx]

        # update color and n's
        improve_threshold = self.tol * max(best_lbd, 1)
        # print("green flag",self.n_g,"yellow flag",self.n_y,"red flag",self.n_r)
        # print("product",product,"improve",improve,"improve_threshold",improve_threshold)
        if (product > self.tol) and (improve > improve_threshold):
            self.n_y = self.n_r = 0
            self.n_g += 1
        elif (product < self.tol) and (improve >= 0):
            self.n_g = self.n_r = 0
            self.n_y += 1
        else:
            self.n_g = self.n_y = 0
            self.n_r += 1

        # update stepsize
        if self.n_g >= self.c_g:
            # factor = min(2.0, 2 * self.factors[-1])
            factor = 2 * self.factors[-1]

        elif self.n_y >= self.c_y:
            # factor = min(2.0, 1.1 * self.factors[-1])
            factor = 1.1 * self.factors[-1]

        elif self.n_r >= self.c_r:
            factor = max(self.factor_min, 0.67 * self.factors[-1])
        else:
            factor = self.factors[-1]

        # record new stepsize
        self.factors.append(factor)

        return factor


class PolyakRule(StepsizeRule):
    ...


class FumeroTVRule(StepsizeRule):
    ...


class ColorTVPaperRule(StepsizeRule):
    """ColorTV exactly as in Frangioni, Gendron & Gorgone (2017), App. A.2 and eq. (2.1),
    written for the Lagrangean dual MAXIMIZATION used here.

    Returns the actual stepsize nu (not beta):
        nu_i = beta_i * (f_lev - L_i) / ||d_i||^2
    where f_lev is an upper bound on the dual value (the best known primal UBD).

    Colors (rho = 1e-6), with improvement dL = L_i - L_{i-1}:
        green  if <g_i, d_{i-1}> >  rho and dL >= rho * max(|L_rec|, 1)
        yellow if <g_i, d_{i-1}> <  rho and dL >= 0
        red    otherwise
    (<g_i, d_{i-1}> as the paper prescribes when <g_i, d_i> carries no information,
    which is the case for STSubgrad where d_i = g_i.)
    beta: min(2, 2 beta) after c_g greens, min(2, 1.1 beta) after c_y yellows,
          max(5e-4, 0.67 beta) after c_r reds.
    Target following: if L_i >= f_lev - 0.05 |f_lev| then f_lev = L_i + 0.05 |f_lev|.
    Defaults are the paper's tuned values for STSubgrad (Table A.1):
        beta_0 = 1.5, c_g = 1, c_y = 50, c_r = 50.
    """

    def __init__(self, f_lev, beta_0=1.5, c_g=1, c_y=50, c_r=50, rho=1e-6):
        if f_lev is None or f_lev == float('inf'):
            raise ValueError("ColorTVPaperRule needs a finite level f_lev (an upper bound on the dual)")
        self.f_lev = f_lev
        self.factor_0 = beta_0
        self.factors = [beta_0]
        self.c_g, self.c_y, self.c_r, self.rho = c_g, c_y, c_r, rho
        self.n_g = self.n_y = self.n_r = 0
        self.stepsizes = []

    def update_stepsize_factor(self, direction, subgradient, lbds, best_lbd, last_direction=None):
        scenarios = list(direction.keys())
        y_set = list(direction[scenarios[0]].keys())

        # color of the last iteration (needs two finite bounds)
        if len(lbds) >= 3:
            improve = lbds[-1] - lbds[-2]
            prod = 0.0
            if last_direction is not None:
                prod = sum(last_direction[s][i] * subgradient[s][i] for s in scenarios for i in y_set)
            if prod > self.rho and improve >= self.rho * max(abs(best_lbd), 1):
                self.n_y = self.n_r = 0; self.n_g += 1
            elif prod < self.rho and improve >= 0:
                self.n_g = self.n_r = 0; self.n_y += 1
            else:
                self.n_g = self.n_y = 0; self.n_r += 1

        beta = self.factors[-1]
        if self.n_g >= self.c_g:
            beta = min(2.0, 2.0 * beta); self.n_g = 0
        elif self.n_y >= self.c_y:
            beta = min(2.0, 1.1 * beta); self.n_y = 0
        elif self.n_r >= self.c_r:
            beta = max(5e-4, 0.67 * beta); self.n_r = 0
        self.factors.append(beta)

        # target following
        L = lbds[-1]
        if L >= self.f_lev - 0.05 * abs(self.f_lev):
            self.f_lev = L + 0.05 * abs(self.f_lev)

        norm2 = sum(direction[s][i] ** 2 for s in scenarios for i in y_set)
        nu = 0.0 if norm2 == 0 else beta * (self.f_lev - L) / norm2
        self.stepsizes.append(nu)
        return nu
