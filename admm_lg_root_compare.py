"""
Root-node comparison of four ways to get Lagrangean-type cuts (6 cuts per scenario each):

  subgrad_old   : regular LG, subgradient with the repo's original ColorTV rule
                  (beta used directly as the step, beta_0 = 1e-5); 5 updates.
  subgrad_paper : regular LG, subgradient with ColorTV as in Frangioni, Gendron &
                  Gorgone (2017): nu = beta (UBD - L)/||d||^2, beta_0 = 1.5,
                  c_g = 1, c_y = 50, c_r = 50; 5 updates.
  admm_plain    : 5 ADMM iterations (rho, ybar_0 = box midpoint, lam_0 = 0); plain
                  Lagrangean solved at lam_0..lam_5 -> linear cuts.
  admm_vu       : the notes' method: 6 penalized ADMM rounds (lam_0..lam_5), every
                  penalized solve gives the concave cut
                  eta_w >= Lb - lam^T (y - ybar) - rho/2 ||y - ybar||^2.

All cuts go into the same Benders master (min sum eta over the box), solved by BARON.
BARON: MaxTime 60 s, EpsR = EpsA = AbsConFeasTol = 1e-6.

Run:  python admm_lg_root_compare.py ex844      (or: process)

edunits_nocp (3 scenarios) uses its own arms:
  admm_c<c> : admm_plain with rho_i = rho0 / w_i^2, rho0 = c * |UBD| / S (w_i = box
              width), stopped when ybar movement and scenario disagreement (both
              relative to w_i) stay below TOL for 2 iterations, at most CAP.
  subgrad_old / subgrad_paper : same number of cuts as the longest admm_c arm, so
              run the admm_c arms first.
Every edunits arm also stores the Benders LB after each cut ('benders_by_ncuts').
"""
import sys
import json
from time import perf_counter
from pathlib import Path

from src.models.lagrangean_model import LagrangeanAlgo, LagrangeanModel

INSTANCES = {
    'process': ('NSPLIB.src.instances.process.process_cpp', 20, -4422.39),
    'ex844': ('NSPLIB.src.instances.ex8_4_4.ex8_4_4_cpp', 20, 748.34),
    'edunits_nocp': ('NSPLIB.src.instances.EDUnits_nocp.EDUnits_nocp', 3, 57608.7),
}
K, RHO = 5, 10.0
TOL, CAP, RHO0_FACTORS = 0.01, 30, (0.1, 1.0, 10.0)
BARON = dict(baron_maxtime=60, baron_epsr=1e-6, baron_epsa=1e-6, baron_feastol=1e-6)
ARM_KW = {
    'subgrad_old': dict(multiplier_source='subgradient', stepsize_rule='colortv'),
    'subgrad_paper': dict(multiplier_source='subgradient', stepsize_rule='colortv_paper'),
    'admm_plain': dict(multiplier_source='admm', admm_iter=K, admm_rho=RHO),
    'admm_vu': dict(multiplier_source='admm_vu', admm_iter=K + 1, admm_rho=RHO),
}


def arm_kwargs(name, arm, n_scen, ubd, res_dir):
    """Return (calc_lbd kwargs, subgradient iteration count)."""
    if name != 'edunits_nocp':
        return ARM_KW[arm], K
    if arm.startswith('admm_c'):
        return dict(multiplier_source='admm', admm_iter=CAP, admm_tol=TOL,
                    admm_rho0=float(arm[6:]) * abs(ubd) / n_scen), K
    files = res_dir.glob(f'admm_lg_root_compare_{name}{n_scen}_admm_c*.json')
    n_cuts = max(json.loads(f.read_text())['n_cuts'] for f in files)
    return ARM_KW[arm], n_cuts - 1


def benders_by_ncuts(alg, root):
    """Benders LB using only the first n cuts per scenario, n = 1..N."""
    out = []
    for n in range(1, len(root.multiplier_set) + 1):
        alg.model.clear_cuts()
        alg.model.add_cuts(root.multiplier_set[:n], root.obj_val_set[:n])
        res = alg.solver.solve(alg.model.aux_models['benders'], **BARON)
        out.append(res['Problem'][0]['Lower bound'])
    return out


def run_arm(name, arm, module, n_scen, ubd, res_dir):
    const_model = __import__(module, fromlist=['const_model']).const_model
    sto_m = const_model() if name == 'edunits_nocp' else const_model(n_scen=n_scen)
    m = LagrangeanModel.from_sto_m(sto_m)
    m.build()
    kw, lag_iter = arm_kwargs(name, arm, n_scen, ubd, res_dir)
    alg = LagrangeanAlgo(m, lag_iter=lag_iter, solver='baron')
    root = alg.node_list.root
    t0 = perf_counter()
    lbd = alg.calc_lbd(root, ubd_provided=ubd, inherit_multiplier=True, **kw, **BARON)
    wall = perf_counter() - t0
    sm = alg.sm
    r = {'arm': arm, 'benders_lbd': lbd, 'gap_to_ref_ubd': ubd - lbd,
         'rel_gap': (ubd - lbd) / abs(ubd), 'wall_time_s': wall,
         'root_box': {str(k): list(v) for k, v in root.bound.items()}}
    if arm == 'admm_vu':
        r |= {'single_bounds': sm.closed_form_lbds, 'n_global_solves': sm.n_solves_admm,
              'sum_Lb_per_iter': [sum(d.values()) for d in sm.admm_lbd_set]}
    elif arm.startswith('admm_'):
        r |= {'single_bounds': sm.lbds[1:], 'n_global_solves': sm.n_solves_admm + sm.n_solves_lag}
    else:
        r |= {'single_bounds': sm.lbds[1:], 'n_global_solves': len(sm.obj_val_set) * n_scen}
        if arm == 'subgrad_paper':
            r |= {'beta_per_iter': sm.stepsize_rule.factors[1:], 'stepsize_per_iter': sm.stepsize_rule.stepsizes}
    if hasattr(sm, 'ybar_set') and sm.ybar_set:
        r['ybar_per_iter'] = [{str(i): v for i, v in yb.items()} for yb in sm.ybar_set]
    r['best_single_bound'] = max(r['single_bounds'])
    r['n_cuts'] = len(sm.obj_val_set)
    if name == 'edunits_nocp':
        r['benders_by_ncuts'] = benders_by_ncuts(alg, root)
        r['obj_val_per_cut'] = sm.obj_val_set
        if arm.startswith('admm_'):
            r |= {'rho0': kw['admm_rho0'], 'converged': sm.converged, 'n_iter': len(sm.y_plus_set),
                  'ybar_move': sm.move_set, 'disagreement': sm.disagree_set, 'no_point': sm.no_point}
    r['baron_points_repaired'] = alg.solver._solver.n_repaired
    r['baron_repairs_failed'] = alg.solver._solver.n_repair_failed
    return r


if __name__ == '__main__':
    # python admm_lg_root_compare.py <instance> [arm]   -> runs one arm, saves its json
    # python admm_lg_root_compare.py <instance> report  -> combines the saved arms
    name = sys.argv[1] if len(sys.argv) > 1 else 'ex844'
    what = sys.argv[2] if len(sys.argv) > 2 else 'all'
    module, n_scen, ubd = INSTANCES[name]
    res_dir = Path(__file__).parent / 'results' / 'LG'
    arms = ([f'admm_c{c:g}' for c in RHO0_FACTORS] + ['subgrad_old', 'subgrad_paper']
            if name == 'edunits_nocp' else list(ARM_KW))
    arm_file = lambda a: res_dir / f'admm_lg_root_compare_{name}{n_scen}_{a}.json'

    if what != 'report':
        for a in (arms if what == 'all' else [what]):
            r = run_arm(name, a, module, n_scen, ubd, res_dir)
            arm_file(a).write_text(json.dumps(r, indent=2, default=str))
        if what != 'all':
            sys.exit(0)

    results = [json.loads(arm_file(a).read_text()) for a in arms if arm_file(a).exists()]
    print(f"\n{name}, {n_scen} scenarios, root node, ref UBD = {ubd}")
    print(f"{'arm':<15}{'Benders LB':>14}{'best single':>14}{'rel gap':>10}{'solves':>8}{'wall s':>9}{'repaired':>10}")
    for r in results:
        print(f"{r['arm']:<15}{r['benders_lbd']:>14.4f}{r['best_single_bound']:>14.4f}"
              f"{r['rel_gap']:>10.2%}{r['n_global_solves']:>8}{r['wall_time_s']:>9.1f}{r['baron_points_repaired']:>10}")
    for r in results:
        print(f"{r['arm']} single bounds: " + ", ".join(f"{v:.4g}" for v in r['single_bounds']))
