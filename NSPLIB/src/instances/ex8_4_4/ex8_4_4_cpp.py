from ...main import StoModelBuilder
from pyomo.environ import ConcreteModel, Var, Constraint, Set, Objective, Param, Reals, minimize

# Ex844 instance matching the C++ Ex844Model (fuzzy-tribble / CrappySolver
# Crappy_Fuzzy_Problem_Library/Ex844.cpp). Not the GAMS ex8_4_4 of
# ex8_4_4_SP.py: here 3 first-stage variables z1, z2, z3 and 2 second-stage
# variables x1[s], x2[s]. 20 scenarios are defined; the first n_scen are kept
# and their probabilities renormalized to sum to 1, as in the C++ constructor.
# Reference UBDs (test.cpp): 583.156 (10 scenarios), 748.34 (20 scenarios).

T1_BASE, T2_BASE = 2.5, 2.0

PERTURB_A = [0.16435402478574515, -0.27625594348335564, -0.5508317712765664, -0.580166837365765,
             0.3759242870403269, 0.49530669273326605, 0.12796293092061584, 0.27539587318079806,
             0.052349989758507444, 0.5220869085453218,
             0.75, -0.8, 0.68, -0.7, 0.85, -0.9, 0.05, 0.2, -0.75, 0.7]
PERTURB_B = [0.3790242649458386, -0.5967137997958223, 0.4288851319050832, -0.5596973096334428,
             0.2755865357159329, -0.3892132552769292, 0.4358147068198639, 0.049753464298910054,
             -0.24034573135513826, -0.09277533456280986,
             -0.7, 0.65, 0.72, -0.78, 0.1, -0.15, 0.85, -0.85, 0.3, -0.55]
TARGET_SHIFT_X1 = [0.2739233746429086, -0.4604265724722594, -0.9180529521276106, -0.9669447289429418,
                   0.6265404784005448, 0.8255111545554434, 0.21327155153435973, 0.4589931219679968,
                   0.08724998293084574, 0.8701448475755365,
                   1.25, -1.333333, 1.133333, -1.166667, 1.416667, -1.5, 0.083333, 0.333333, -1.25, 1.166667]
TARGET_SHIFT_X2 = [0.6317071082430643, -0.9945229996597038, 0.7148085531751387, -0.9328288493890713,
                   0.45931089285988813, -0.648688758794882, 0.7263578446997732, 0.08292244049818343,
                   -0.40057621892523043, -0.1546255576046831,
                   -1.166667, 1.083333, 1.2, -1.3, 0.166667, -0.25, 1.416667, -1.416667, 0.5, -0.916667]
PROB = [0.14337344, 0.08236041, 0.15333038, 0.06222044, 0.09313739,
        0.07243643, 0.10586093, 0.14440115, 0.08138826, 0.06149118,
        0.12, 0.08, 0.1, 0.11, 0.09, 0.07, 0.13, 0.1, 0.11, 0.09]


def const_model(n_scen=20):
    if not 1 <= n_scen <= len(PROB):
        raise ValueError(f"ex8_4_4_cpp defines {len(PROB)} scenarios; n_scen must be in 1..{len(PROB)}")

    pm = ConcreteModel()

    pm.S = Set(initialize=list(range(n_scen)))
    total = sum(PROB[:n_scen])
    pm.prob = Param(pm.S, initialize={s: PROB[s] / total for s in range(n_scen)})
    pm.pa = Param(pm.S, initialize={s: PERTURB_A[s] for s in range(n_scen)})
    pm.pb = Param(pm.S, initialize={s: PERTURB_B[s] for s in range(n_scen)})
    pm.T1 = Param(pm.S, initialize={s: T1_BASE + TARGET_SHIFT_X1[s] for s in range(n_scen)})
    pm.T2 = Param(pm.S, initialize={s: T2_BASE + TARGET_SHIFT_X2[s] for s in range(n_scen)})

    # first-stage variables
    pm.z1 = Var(within=Reals, bounds=(0, 2))
    pm.z2 = Var(within=Reals, bounds=(0, 2))
    pm.z3 = Var(within=Reals, bounds=(1, 2))

    # second-stage variables
    pm.x1 = Var(pm.S, within=Reals, bounds=(0, 4))
    pm.x2 = Var(pm.S, within=Reals, bounds=(0, 4))

    def _obj(m, s):
        return 1000 * m.prob[s] * ((m.x1[s] - m.T1[s]) ** 2 + (m.x2[s] - m.T2[s]) ** 2
                                   + (m.z1 - 1.0) ** 2 + (m.z2 - 1.0) ** 2 + (m.z3 - 1.5) ** 2)

    pm.obj = Objective(sense=minimize, expr=sum(_obj(pm, s) for s in pm.S))

    # first-stage constraint (g0 <= 0 in the C++ model)
    pm.g0 = Constraint(expr=0.5 - pm.z1 * pm.z2 <= 0)

    def g1(m, s):
        return m.z1 * m.x1[s] + m.x2[s] - (3.0 + m.pa[s]) <= 0
    pm.g1 = Constraint(pm.S, rule=g1)

    def g2(m, s):
        return m.z2 * m.x2[s] - 0.5 ** m.z3 * m.x1[s] - (1.0 + m.pb[s]) <= 0
    pm.g2 = Constraint(pm.S, rule=g2)

    # model transformation -----------------------------------------------------

    builder = StoModelBuilder('pyomo', name='ex8_4_4_cpp', m_type='NLP', hint=False)

    scenarios = list(pm.S)
    var1_names = ['z1', 'z2', 'z3']
    con1_names = ['g0']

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
