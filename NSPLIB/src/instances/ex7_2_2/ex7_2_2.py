
from ...main import StoModelBuilder
from pyomo.environ import ConcreteModel, Var, Constraint, Set, Objective, Param, Reals


def const_model(n_scen=5):
    """Ex 7.2.2 two-stage instance; scenario data matches the C++
    CrappySolver Ex722Model (diverse scenarios, UBD -92551.4 with 5
    scenarios, -37283.5 with 20). n_scen keeps the first n_scen of 20."""
    if not 1 <= n_scen <= 20:
        raise ValueError("ex7_2_2 defines 20 scenarios; n_scen must be in 1..20")

    pm = ConcreteModel()

    pm.S = Set(initialize=list(range(n_scen)))

    probability = 1 / n_scen
    pm.prob = Param(pm.S, initialize={s: probability for s in range(n_scen)})

    # ------------------------------------------------------------------
    # Scenario data, same as Ex722.cpp. e1-e4 only share a common
    # first-stage manifold if a3/a1 and a4/a2 are the same in every
    # scenario, so k1 scales the pair (a1, a3) and k2 the pair (a2, a4).
    # budget is the e5 bound, recourse the second-stage price.
    # Scenarios 0-4 are the "new diverse" five; 5-19 are the extra ones.
    # ------------------------------------------------------------------
    k1 = [3.5, 0.4, 0.8, 1.0, 0.8,
          5.0, 0.15, 2.0, 0.2, 4.0, 0.3, 1.5, 2.5, 0.15, 2.5, 0.6, 3.0, 1.2, 0.25, 4.5]
    k2 = [0.4, 5.0, 0.4, 15.0, 2.5,
          0.15, 20.0, 8.0, 0.2, 20.0, 1.0, 0.15, 0.3, 3.0, 0.6, 12.0, 0.5, 0.3, 18.0, 1.5]
    budget = [12.5, 5.5, 15.5, 9.0, 7.5,
              18.0, 4.8, 20.0, 6.0, 12.0, 17.0, 5.0, 8.0, 19.0, 4.5, 14.0, 6.5, 11.0, 10.0, 16.0]
    recourse = [45000.0, 40000.0, 25.0, 100.0, 60000.0,
                80000.0, 10.0, 70000.0, 5.0, 90000.0, 30000.0, 8.0, 50.0, 85000.0,
                15.0, 75000.0, 12.0, 95000.0, 3.0, 40000.0]

    pm.perturb = Param(pm.S, initialize={s: budget[s] for s in range(n_scen)})

    pm.a1 = Param(pm.S, initialize={s: 0.09755988 * k1[s] for s in range(n_scen)})
    pm.a2 = Param(pm.S, initialize={s: 0.0965842812 * k2[s] for s in range(n_scen)})
    pm.a3 = Param(pm.S, initialize={s: 0.0391908 * k1[s] for s in range(n_scen)})
    pm.a4 = Param(pm.S, initialize={s: 0.03527172 * k2[s] for s in range(n_scen)})

    recourse_cost_vals = {s: recourse[s] for s in range(n_scen)}
    pm.recourse_cost = Param(pm.S, initialize=recourse_cost_vals)

    # first-stage variables
    pm.x0 = Var(within=Reals, bounds=(0, 1))
    pm.x1 = Var(within=Reals, bounds=(0, 1))
    pm.x2 = Var(within=Reals, bounds=(0, 1))
    pm.x3 = Var(within=Reals, bounds=(0, 1))

    # second-stage variables
    pm.x4 = Var(pm.S, within=Reals, bounds=(1e-5, 16))
    pm.x5 = Var(pm.S, within=Reals, bounds=(1e-5, 16))

    pm.obj = Objective(
        sense=1,
        expr=sum(
            pm.prob[s] * (-1000000 * pm.x3 + pm.recourse_cost[s] * (pm.x4[s] + pm.x5[s]))
            for s in pm.S
        ),
    )

    def e1(m, s):
        return m.a1[s] * m.x1 * m.x4[s] + m.x0 - 1 == 0
    pm.e1 = Constraint(pm.S, rule=e1)

    def e2(m, s):
        return m.a2[s] * m.x2 * m.x5[s] + m.x1 - m.x0 == 0
    pm.e2 = Constraint(pm.S, rule=e2)

    def e3(m, s):
        return m.a3[s] * m.x2 * m.x4[s] + m.x2 + m.x0 - 1 == 0
    pm.e3 = Constraint(pm.S, rule=e3)

    def e4(m, s):
        return m.a4[s] * m.x3 * m.x5[s] + m.x3 - m.x0 + m.x1 - m.x2 == 0
    pm.e4 = Constraint(pm.S, rule=e4)

    def e5(m, s):
        return m.x4[s] ** 0.5 + m.x5[s] ** 0.5 - m.perturb[s] <= 0
    pm.e5 = Constraint(pm.S, rule=e5)

    # model transformation -----------------------------------------------------

    builder = StoModelBuilder('pyomo', name='ex7_2_2', m_type='NLP', hint=False)

    scenarios = list(pm.S)

    var1_names = ['x' + str(i) for i in range(0, 4)]
    con1_names = []

    def _obj(m, s):
        return m.prob[s] * (-1000000 * m.x3 + m.recourse_cost[s] * (m.x4[s] + m.x5[s]))

    objs = {s: _obj for s in scenarios}

    _content = {
        'pm': pm,
        'y_set': var1_names,
        'scenarios': scenarios,
        'con_1': con1_names,
        'objs': objs,
        'obj_sense': 1,
    }

    sto_m = builder.build(**_content)

    return sto_m