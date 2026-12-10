from ...main import StoModelBuilder
from pyomo.environ import ConcreteModel, Var, Constraint, Set, Objective, Param, Reals, minimize

# Process instance matching the C++ CrappySolver ProcessModel (40 scenarios
# defined, the first n_scen kept, equal probabilities). It differs from
# process_SP.py (3 scenarios): per-scenario price in the objective plus a
# market-saturation term beta*x4^2, a single-sided e2, other perturb values.
# Reference UBDs (test.cpp): -4422.39 (20 scenarios), -7264.69 (40 scenarios).

BETA = 0.0035   # kVolumeCoeff in ProcessModel.cpp

PERTURB = [-2.7, -2.1, -1.5, -0.9, -0.3, 0.3, 0.9, 1.5, 2.1, 2.7,
           -4.5, -3.9, -3.3, 3.3, 3.9, 4.5, -4.2, 4.2, -3.6, 3.6,
           -5.4, 5.4, -5.1, 5.1, -4.8, 4.8, -2.4, 2.4, -1.2, 1.2,
           -0.6, 0.6, -5.7, 5.7, -3.0, 3.0, -0.1, 0.1, -4.0, 4.0]

PRICE = [0.020, 0.030, 0.040, 0.050, 0.060, 0.080, 0.110, 0.150, 0.200, 0.260,
         0.005, 0.010, 0.320, 0.007, 0.340, 0.360, 0.380, 0.015, 0.400, 0.009,
         0.450, 0.003, 0.002, 0.420, 0.300, 0.012, 0.350, 0.004, 0.440, 0.006,
         0.090, 0.170, 0.280, 0.001, 0.480, 0.008, 0.130, 0.230, 0.025, 0.380]


def const_model(n_scen=20):
    if not 1 <= n_scen <= len(PERTURB):
        raise ValueError(f"process_cpp defines {len(PERTURB)} scenarios; n_scen must be in 1..{len(PERTURB)}")

    pm = ConcreteModel()

    pm.S = Set(initialize=list(range(n_scen)))
    pm.perturb = Param(pm.S, initialize={s: PERTURB[s] for s in range(n_scen)})
    pm.price = Param(pm.S, initialize={s: PRICE[s] for s in range(n_scen)})
    pm.prob = Param(pm.S, initialize={s: 1 / n_scen for s in range(n_scen)})

    # first-stage variables
    pm.x1 = Var(within=Reals, bounds=(10, 2000), initialize=1745)
    pm.x2 = Var(within=Reals, bounds=(0, 16000), initialize=12000)
    pm.x3 = Var(within=Reals, bounds=(0, 120), initialize=110)
    pm.x5 = Var(within=Reals, bounds=(0, 2000), initialize=1974)

    # second-stage variables
    pm.x4 = Var(pm.S, within=Reals, bounds=(0, 5000), initialize=3048)
    pm.x6 = Var(pm.S, within=Reals, bounds=(85, 93), initialize=89.2)
    pm.x7 = Var(pm.S, within=Reals, bounds=(90, 95), initialize=92.8)
    pm.x8 = Var(pm.S, within=Reals, bounds=(3, 12), initialize=8)
    pm.x9 = Var(pm.S, within=Reals, bounds=(1.2, 4), initialize=3.6)
    pm.x10 = Var(pm.S, within=Reals, bounds=(145, 162), initialize=145)

    def _obj(m, s):
        return m.prob[s] * (5.04 * m.x1 + 0.035 * m.x2 + 10 * m.x3 + 3.36 * m.x5
                            - m.price[s] * m.x4[s] * m.x7[s] + BETA * m.x4[s] ** 2)

    pm.obj = Objective(sense=minimize, expr=sum(_obj(pm, s) for s in pm.S))

    def e1(m, s):
        return -m.x1 * (-0.00667 * m.x8[s] ** 2 + 0.13167 * m.x8[s] + 1.12) + m.x4[s] == m.perturb[s]
    pm.e1 = Constraint(pm.S, rule=e1)

    # single-sided, as in the C++ model
    def e2(m, s):
        return -m.x1 + 1.22 * m.x4[s] - m.x5 <= m.perturb[s]
    pm.e2 = Constraint(pm.S, rule=e2)

    def e3(m, s):
        return -0.001 * m.x4[s] * m.x9[s] * m.x6[s] == (m.perturb[s] - m.x3) * (98 - m.x6[s])
    pm.e3 = Constraint(pm.S, rule=e3)

    def e4(m, s):
        return 0.038 * m.x8[s] ** 2 - 1.098 * m.x8[s] - 0.325 * m.x6[s] + m.x7[s] == 57.425
    pm.e4 = Constraint(pm.S, rule=e4)

    def e5(m, s):
        return m.x2 + m.x5 == m.x1 * m.x8[s]
    pm.e5 = Constraint(pm.S, rule=e5)

    def e6(m, s):
        return m.x9[s] + 0.222 * m.x10[s] == 35.82
    pm.e6 = Constraint(pm.S, rule=e6)

    def e7(m, s):
        return -3 * m.x7[s] + m.x10[s] == -133
    pm.e7 = Constraint(pm.S, rule=e7)

    # model transformation -----------------------------------------------------

    builder = StoModelBuilder('pyomo', name='process_cpp', m_type='NLP', hint=False)

    scenarios = list(pm.S)
    var1_names = ['x1', 'x2', 'x3', 'x5']
    con1_names = []

    objs = {s: _obj for s in scenarios}

    _content = {
        'pm': pm,
        'y_set': var1_names,
        'scenarios': scenarios,
        'con_1': con1_names,
        'objs': objs,
        'obj_sense': 1,
    }

    return builder.build(**_content)
