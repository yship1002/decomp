###############################################################################
# EDUnits_nocp with only the true first-stage degrees of freedom: rec1..3, cf1..3.
#
# Same unit equations as EDUnits_nocp. A unit sends the share rec of its inlet N
# and the share q = rec/cf of its inlet mass (= volume) to the concentrate, so the
# mixer balances are linear in the inlet flows and can be solved for them:
#
#   x1 = feed + (1 - s2) x2,   x2 = s1 x1 + (1 - s3) x3,   x3 = s2 x2
#   =>  x2 = s1 feed / D(s),   D(s) = (1 - s1)(1 - s2) + s2 s3
#
# with s = rec for nitrogen and s = q for mass. Inlet water = (mass - MN N) / MW.
# First-stage constraints are multiplied through by D > 0, so they have no division.
#
# The model is built from EDUnits_nocp: the network constraints, the linking
# constraints and the outlet/inlet stream variables of the original model are
# removed, rec and cf are added, and the unit inlets are written as expressions of
# them. (An earlier version went through a 12-variable model, EDUnits_nocp_rcf, with
# the inlet flows as first-stage variables; it has been merged into this file.)
###############################################################################
from math import sqrt

import pyomo.environ as pyo

from ...main import StoModelBuilder
from ..EDUnits_nocp.EDUnits_nocp import const_model as original_model

N_MAX, W_MAX = 10, 500                      # stream bounds of the original model
CONC_CAP = 40000                            # mg-N/L
UNITS = (1, 2, 3)
Y = ['rec1', 'cf1', 'rec2', 'cf2', 'rec3', 'cf3']
UBD = 85139.2          # given: cost of the best known feasible point
                       # (rec = 0.71725, 0.99949, 0.9419; cf = 6.04607, 3.53173, 1.06599)
MN, MW = 14.0067, 18.01528

# physical constants and unit cost coefficients of EDUnits_nocp
CELLS, FAR, RT = 500, 96485.3321, 8.314 * 298.15
VSALT = 14 * 0.018 / 1000 + 53.491 * 0.001 / 1000     # m3 moved per mol of salt
KD = 1e-12 / 0.00011 + 1e-12 / 0.000105               # salt back-diffusion, m/s
KW = (7.79e-11 + 6.29e-11) / 3600 * 2 * RT            # osmosis, m4/(mol s)
RMEM, KCOND = 2.5e-4 + 1.8e-4, 149.6e-4
KE = 0.08147 * 24e-3 * 7 * 365                        # opex1 = KE (V_blank + 500 V) I
CAPX = 6800 + 2 * 100 * (CELLS - 2)
VNO = 2 * 0.9 * RT / FAR                              # non-ohmic volts per ln(cC/cD)
CUR = 2 * sqrt(CAPX * KE * (CELLS * RMEM + 2.5e-5))   # cost per ampere, at the best width
KAPPA = CUR * FAR / (0.9 * CELLS)                     # cost per mol/s of salt moved


def conc_at(mgl):
    """mol/m3 at the spec 'mgl' as the model defines it (N/W mass ratio)."""
    r = mgl * MW / MN / 1e6
    return r * 1e6 / (MN * r + MW)


def feed_and_root(pm, y_bound):
    """Feed (mol/s of N, g/s of mass) and the root box of (rec, cf), tightened by flowSplit >= 0.1."""
    feed = (pyo.value(pm.molNFeed), pyo.value(pm.flowFeed) * pyo.value(pm.densityH2OGM3))
    root = {k: tuple(y_bound[k]) for k in Y}
    for u in UNITS:                                    # rec/cf >= 0.1 (flowSplit >= 0.1)
        lo, up = root[f'rec{u}']
        root[f'rec{u}'] = (max(lo, 0.1), up)
        lo, up = root[f'cf{u}']
        root[f'cf{u}'] = (lo, min(up, 10.0))
    return feed, root


def const_model(returnPyomoModel: bool = False):
    pm = original_model(returnPyomoModel=True)
    v = pyo.value
    MN, MW, rho = v(pm.molweightN), v(pm.molweightH2OgMol), v(pm.densityH2OGM3)
    n_feed, m_feed = v(pm.molNFeed), v(pm.flowFeed) * rho          # mol/s, g/s
    k400, k30000, kcap = (c * MW / MN / 1e6 for c in (400, 30000, CONC_CAP))   # molN / molW
    conc = lambda k: k / (MW + k * MN)                    # the same limit as molN / gram

    # ---- drop the old network constraints, linking constraints and outlet streams
    old = ['conMolNMixer1', 'conMolWMixer1', 'conMolNMixer2', 'conMolWMixer2',
           'conPurityED1', 'conPurityED3'] + [f'conConcUBStream{k}' for k in range(1, 9)] \
        + [f'conMol{c}Stream{k}' for c in 'NW' for k in (2, 3, 5, 6, 7, 8)]
    for name in old:
        pm.del_component(name)
    for k in (2, 3, 6, 7, 8):
        pm.del_component(f'molNStream{k}')
        pm.del_component(f'molWStream{k}')

    # ---- rec and cf. The least inlet N is n_feed for unit 1 (mixer 1); units 2 and 3 carry
    # at least the N that must leave in conc3 = feed - dil1 (dil1 limited by its purity).
    n_min = n_feed - k400 * v(pm.molWFeed)
    for u, n_lo in ((1, n_feed), (2, n_min), (3, n_min)):
        # cf = c_conc / c_in <= (cap on c_conc) / (lowest c_in in the inlet box)
        c_in_min = n_lo / ((MN * n_lo + MW * W_MAX) / rho)
        setattr(pm, f'rec{u}', pyo.Var(bounds=(1e-5, 1), initialize=0.5))
        setattr(pm, f'cf{u}', pyo.Var(bounds=(1, CONC_CAP / MN / c_in_min), initialize=2))

    R = {u: getattr(pm, f'rec{u}') for u in UNITS}
    CF = {u: getattr(pm, f'cf{u}') for u in UNITS}
    q = {u: R[u] / CF[u] for u in UNITS}

    def solve_inlets(s, feed):
        """Numerators of the three inlet flows and the common denominator."""
        d = (1 - s[1]) * (1 - s[2]) + s[2] * s[3]
        x2 = s[1] * feed                                   # times 1/d
        return {1: feed * d + (1 - s[2]) * x2, 2: x2, 3: s[2] * x2}, d

    a, dn = solve_inlets(R, n_feed)                        # N_in = a / dn
    b, dm = solve_inlets(q, m_feed)                        # mass_in = b / dm

    # ---- unit inlets become expressions of rec and cf
    n_in = {u: a[u] / dn for u in UNITS}
    mass_in = {u: b[u] / dm for u in UNITS}
    for u, mass_name, conc_name in ((1, 'massStream1', 'concStream1'),
                                    (2, 'massStream4', 'concStream4'),
                                    (3, 'massStream5', 'concStream5In')):
        getattr(pm, mass_name).set_value(mass_in[u])
        getattr(pm, conc_name).set_value(n_in[u] * rho / mass_in[u])
    def recovery_rule(m, u):
        n_c = m.concOutConcentrateND[u] * m.scaleFacConc[u] \
            * m.flowOutConcentrateND[u] * m.scaleFacFlow[u] * m.numCells
        return n_c == R[u] * n_in[u]
    pm.conRecovery = pyo.Constraint(pm.units, rule=recovery_rule)

    def cf_rule(m, u):
        return m.concOutConcentrateND[u] * m.scaleFacConc[u] * (mass_in[u] / rho) == CF[u] * n_in[u]
    pm.conConcFactor = pyo.Constraint(pm.units, rule=cf_rule)

    # ---- drop the inlet variables
    for k in (1, 4, 5):
        pm.del_component(f'molNStream{k}')
        pm.del_component(f'molWStream{k}')

    # ---- valid bounds on rec (they also keep D(rec) >= rec2 rec3 > 0)
    R[1].setlb(1 - (n_feed - n_min) / n_feed)     # (1 - rec1) N_in1 <= most N in dil1
    R[2].setlb(n_min / N_MAX)                     # rec2 N_in2 = N_in3 >= n_min
    R[3].setlb(n_min / N_MAX)

    # ---- network constraints, all in rec and cf
    # concentration (molN per gram) of a unit inlet is (a dm) / (b dn)
    network = {
        'conPurityED1': (1 - R[1]) * a[1] * dm <= conc(k400) * (1 - q[1]) * b[1] * dn,
        'conPurityED3': CF[3] * a[3] * dm >= conc(k30000) * b[3] * dn,
    }
    for u in UNITS:       # dilute <= inlet <= concentrate (cf >= 1): cap the concentrate only
        network[f'conCapConc{u}'] = CF[u] * a[u] * dm <= conc(kcap) * b[u] * dn
        network[f'conNmax{u}'] = a[u] <= N_MAX * dn
        network[f'conWmax{u}'] = b[u] * dn - MN * a[u] * dm <= MW * W_MAX * dn * dm
    for name, expr in network.items():
        setattr(pm, name, pyo.Constraint(expr=expr))

    if returnPyomoModel:
        return pm

    builder = StoModelBuilder('pyomo', name='EDUnit_rcf6', m_type='NLP', hint=False)

    def _obj(m, u):
        return m.capex[u] + m.opex1[u] + m.opex2[u]

    return builder.build(pm=pm, y_set=[f'{n}{u}' for n in ('rec', 'cf') for u in UNITS],
                         scenarios=list(pm.units), con_1=list(network),
                         objs={u: _obj for u in pm.units}, obj_sense=1)


def scenario_model(s, box, feed, hs=True, x_set=None):
    """min f_s + h_s on a box of (rec, cf).

    Unit s carries every equation and variable bound of EDUnits_nocp (flowSplit >= 0.1),
    including both channel thicknesses and the pumping cost. Nothing is dropped or fixed.
    Intermediate quantities are explicit bounded variables so that Gurobi can bound them,
    and outlet flows and concentrations are written directly in terms of y.
    Flows are in L/s (= kg/s), concentrations in mol/m3, unit flows in the model's ND units.
    memLength and costTotal appear in no equation and are left out.
    """
    n_feed, m_feed = feed[0], feed[1] / 1000
    c_dil_max, c_conc_min, c_cap = (conc_at(v) for v in (400, 30000, 40000))
    n_min = n_feed - c_dil_max * m_feed            # least N that has to reach conc3
    SF, SC = 5.388e-6, 396.7                       # flow and concentration scale factors
    ND = 500 * SF * 1000                           # L/s of a whole unit per ND flow unit
    KE2 = 0.08147 * 24e-3 * CELLS * 7 * 365        # pumping cost factor
    m = pyo.ConcreteModel()
    U = pyo.Set(initialize=UNITS)
    m.U = U
    m.rec = pyo.Var(U, bounds=lambda _, t: box[f'rec{t}'])
    m.cf = pyo.Var(U, bounds=lambda _, t: box[f'cf{t}'])
    m.icf = pyo.Var(U, bounds=lambda _, t: (1 / box[f'cf{t}'][1], 1 / box[f'cf{t}'][0]))
    m.q = pyo.Var(U, bounds=lambda _, t: (box[f'rec{t}'][0] / box[f'cf{t}'][1],
                                          min(1.0, box[f'rec{t}'][1] / box[f'cf{t}'][0])))
    nlo = {1: n_feed, 2: n_min, 3: n_min}
    mhi = (MN * 10 + MW * 500) / 1000
    m.n = pyo.Var(U, bounds=lambda _, t: (nlo[t], 10))
    m.M = pyo.Var(U, bounds=lambda _, t: (m_feed if t == 1 else MN * nlo[t] / 1000, mhi))
    m.c = pyo.Var(U, bounds=lambda _, t: (1000 * nlo[t] / mhi, c_cap))
    m.mv = pyo.Var(U, bounds=(0, 1))                # salt the price is charged on, mol/s
    m.e = pyo.ConstraintList()
    for t in UNITS:
        m.e.add(m.icf[t] * m.cf[t] == 1)
        m.e.add(m.q[t] == m.rec[t] * m.icf[t])
        m.e.add(m.q[t] >= 0.1)          # flowSplit >= 0.1 and water only enters the concentrate
        m.e.add(m.c[t] * m.M[t] == 1000 * m.n[t])
        m.e.add(m.cf[t] * m.c[t] <= c_cap)
        m.e.add(m.mv[t] * (1 - VSALT * m.c[t]) == m.n[t] * m.rec[t] * (1 - m.icf[t]))
        # stream bounds of the original model (N in [1e-5, 10], W in [1e-5, 500])
        for share_n, share_m in ((m.rec[t], m.q[t]), (1 - m.rec[t], 1 - m.q[t])):
            m.e.add(m.n[t] * share_n >= 1e-5)
            m.e.add(m.M[t] * share_m - MN * m.n[t] * share_n / 1000 <= MW * 500 / 1000)
        m.e.add(MN * m.n[t] / 1000 + MW * 500 / 1000 >= m.M[t])          # inlet water <= 500
    for x, share in ((m.n, m.rec), (m.M, m.q)):
        feed_x = n_feed if x is m.n else m_feed
        m.e.add(x[1] == feed_x + (1 - share[2]) * x[2])
        m.e.add(x[2] == share[1] * x[1] + (1 - share[3]) * x[3])
        m.e.add(x[3] == share[2] * x[2])
    m.e.add(m.c[1] * (1 - m.rec[1]) <= c_dil_max * (1 - m.q[1]))           # purity of dil1
    m.e.add(m.cf[3] * m.c[3] >= c_conc_min)                                # purity of conc3

    # ---- unit s: original variables and bounds
    t = s
    m.I = pyo.Var(bounds=(1, 200))
    m.split = pyo.Var(bounds=(0.1, 1))
    m.w = pyo.Var(bounds=(0.01, 10))
    m.hc = pyo.Var(bounds=(0.001, 0.01))
    m.hd = pyo.Var(bounds=(0.001, 0.01))
    m.Qc = pyo.Var(bounds=(1e-3, 100))                                      # ND
    m.Qd = pyo.Var(bounds=(1e-3, 10))                                       # ND
    m.cc = pyo.Var(bounds=(1e-3 * SC, 100 * SC))
    m.cd = pyo.Var(bounds=(1e-3 * SC, 100 * SC))
    m.L = pyo.Var(bounds=(2e-4 / VNO, 0.5 / VNO))                           # ln(avg_c/avg_d)
    m.V = pyo.Var(bounds=(0, 5))                                            # voltCellPair
    m.resc = pyo.Var(bounds=(1e-6, 1e-2))
    m.resd = pyo.Var(bounds=(1e-6, 1e-2))
    m.capex = pyo.Var(bounds=(0, 1e6))
    m.opex1 = pyo.Var(bounds=(0, 1e6))
    m.opex2 = pyo.Var(bounds=(0, 1e6))
    # ---- intermediates
    m.w2 = pyo.Var(bounds=(1e-4, 100))                                       # w^2
    m.J = pyo.Var(bounds=(0.01, 5 / RMEM))                                  # I / w^2
    m.salt = pyo.Var(bounds=(0, 200 * CELLS * 0.9 / FAR))                   # mol/s, all cells
    m.qic = pyo.Var(bounds=(0, mhi / ND))                                   # ND
    m.qid = pyo.Var(bounds=(0, mhi / ND))
    m.ac = pyo.Var(bounds=(5e-4, 100))                  # mean channel flow (in+out)/2, ND
    m.ad = pyo.Var(bounds=(5e-4, 10))
    m.kc = pyo.Var(bounds=(0.1, 1))                                         # 1/(1000 h)
    m.kd = pyo.Var(bounds=(0.1, 1))

    c_in, F = m.c[t], m.M[t]
    avg_c, avg_d = (m.cc + c_in) / 2, (m.cd + c_in) / 2
    dC = (m.cc - m.cd) / 2
    # outlets in terms of y
    m.e.add(m.cc == m.cf[t] * c_in)
    m.e.add(m.cd * (1 - m.q[t]) == c_in * (1 - m.rec[t]))
    m.e.add(m.Qc * ND == m.q[t] * F)
    m.e.add(m.Qd * ND == (1 - m.q[t]) * F)
    # flows into the channels
    m.e.add(m.qic * ND == m.split * F)
    m.e.add(m.qid * ND == F - m.split * F)
    # component and volume balances (the dilute ones follow from these)
    m.e.add(m.w2 == m.w ** 2)
    m.e.add(m.salt == CELLS * 0.9 / FAR * m.I - CELLS * KD * dC * m.w2)
    m.e.add(m.salt == m.n[t] * m.rec[t] - m.split * m.n[t])
    m.e.add(m.Qc * ND == m.qic * ND + 1000 * VSALT * m.salt + 1000 * CELLS * KW * dC * m.w2)
    # resistances, voltage, costs
    m.e.add(m.resc * KCOND * avg_c == m.hc)
    m.e.add(m.resd * KCOND * avg_d == m.hd)
    m.e.add(avg_c == avg_d * pyo.exp(m.L))
    m.e.add(m.J * m.w2 == m.I)
    m.e.add(m.V == VNO * m.L + (m.resc + m.resd + RMEM) * m.J)
    m.e.add(m.capex == CAPX * m.w2)
    m.e.add(m.opex1 == KE * (2.5e-5 * m.J + CELLS * m.V) * m.I)
    # pumping: with f = 1400/Re (conc) and 104.5/Re^0.37 (dil), Re = 2e6 Q/w, the pressure
    # drop times the mean flow Q is 0.175 Q^2/h^3 and 26125 (2e6)^-0.37 Q^2.63 w^-0.63/h^3
    m.e.add(m.ac == (m.Qc + m.qic) / 2)
    m.e.add(m.ad == (m.Qd + m.qid) / 2)
    m.e.add(m.kc * m.hc * 1000 == 1)
    m.e.add(m.kd * m.hd * 1000 == 1)
    m.e.add(m.opex2 == KE2 * 1e9 * (0.175 * SF ** 2 * m.ac ** 2 * m.kc ** 3
                                    + 26125 * 2e6 ** -0.37 * SF ** 2.63
                                    * m.ad ** 2.63 * m.w ** -0.63 * m.kd ** 3))
    # implied by the equations above (nothing is cut off); they speed up the solver
    volt = KE * CELLS * VNO * m.L * m.I
    cost = m.capex + m.opex1 + m.opex2
    m.e.add(m.salt >= m.mv[s])
    m.e.add(cost >= CUR * m.I + volt)
    m.e.add(cost >= KAPPA * m.salt + volt)
    m.cost = pyo.Expression(expr=cost)
    extra = KAPPA / len(UNITS) * sum(m.mv[u] for u in UNITS) - KAPPA * m.mv[s] if hs else 0
    m.obj = pyo.Objective(expr=cost + extra)
    # the repo's CZ code addresses first-stage variables as m.y[name] and the unit's
    # second-stage variables as m.x[s, name]
    m.y = pyo.Reference({f'{n}{u}': getattr(m, n)[u] for n in ('rec', 'cf') for u in UNITS})
    if x_set:
        m.x = pyo.Var([s], list(x_set), bounds=(0, 1e6))     # unused placeholders
    return m
