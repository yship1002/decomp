"""
Compare CZ with and without scenario-wise OBBT at the root node.

Usage (from the project folder):
    python run_obbt_compare.py <model> <obbt|noobbt>

    model: crude, ex844, fleccs, pooling, poutil, process

The settings of every model are copied from its script in results/CZ, so the two
variants differ only in the root OBBT. Scenario OBBT always uses BARON, also for
the models whose branch and bound uses Gurobi.

Output: the log goes to stdout, the solved algorithm object to
<model>_<variant>.pkl in $OBBT_OUT (default results_obbt/).

Set the environment variable MAX_TIME (seconds) to shorten a run for testing.
"""
import os
import sys
from pathlib import Path

import dill

from src.models.cz_model import CaoZavalaModel, CaoZavalaAlgo

OUT_DIR = Path(os.environ.get('OBBT_OUT', Path(__file__).resolve().parent / 'results_obbt'))
DAY = 3600 * 24


def _cz_model(sto_m):
    m = CaoZavalaModel.from_sto_m(sto_m)
    m.build()
    return m


# Each function returns (model, solver name, arguments of alg.solve).

def crude():
    from NSPLIB.src.instances.crude_selection.crude_selection import const_model
    m = _cz_model(const_model())

    binary_y_val = {f'pickCrude[{i}]': 0 for i in range(1, 11)}
    for i in (2, 3, 4, 8, 10):
        binary_y_val[f'pickCrude[{i}]'] = 1
    m.fix_binary_y(binary_y_val)

    eps = 0.5
    center = {2: 150.87595641747944, 3: 201.29570746971186,
              4: 56.18456149457359, 8: 162.2466500589715,
              10: 18.848116800048512}
    y_bound = m.y_bound
    for i in range(1, 11):
        c = center.get(i)
        y_bound[f'crudeQuantity[{i}]'] = (0, 0) if c is None else (c - eps, c + eps)
    m.update_y_bound(y_bound)

    return m, 'baron', dict(max_iter=1e5, max_time=DAY, tol=1e-4,
                            ubd_local_solve=1, ubd_midpt_fix=0,
                            ubd_provided=-18350.146929613762)


def ex844():
    from NSPLIB.src.instances.ex8_4_4.ex8_4_4_SP import const_model
    m = _cz_model(const_model())
    return m, 'baron', dict(max_iter=1e8, max_time=DAY, tol=1e-3,
                            ubd_midpt_fix=0, ubd_local_solve=0,
                            ubd_provided=0.33272286571778786)


def fleccs():
    from NSPLIB.src.instances.FLECCS.src.pyomo_model.model import const_model
    m = _cz_model(const_model(n_day=7, week_diff=52))
    return m, 'gurobi', dict(max_iter=1e8, max_time=3600 * 12, tol=1e-3,
                             ubd_midpt_fix=1, ubd_local_solve=0,ubd_provided=-4.9446E+08)


def pooling():
    from NSPLIB.src.instances.pooling_contract_selection.pooling import const_model
    m = _cz_model(const_model())

    binary_y_val = {f'lambd[{i}]': 0 for i in range(1, 6)}
    binary_y_val.update({f'theta[{i}]': 0 for i in range(1, 5)})
    for name in ('lambd[1]', 'lambd[2]', 'lambd[5]', 'theta[1]', 'theta[4]'):
        binary_y_val[name] = 1
    m.fix_binary_y(binary_y_val)

    eps = 3
    center = {'A[1]': 300.0, 'A[2]': 201.92127476313524, 'A[5]': 245.18105081826008,
              'S[1]': 247.10232558139526, 'S[4]': 500.0}
    y_bound = {k: (v - eps, v + eps) for k, v in center.items()}
    for name in ('A[3]', 'A[4]', 'S[2]', 'S[3]'):
        y_bound[name] = (0.0, 0.0)
    order = ['A[1]', 'A[2]', 'A[3]', 'A[4]', 'A[5]', 'S[1]', 'S[2]', 'S[3]', 'S[4]']
    m.update_y_bound({k: y_bound[k] for k in order})

    return m, 'baron', dict(max_iter=1e8, max_time=DAY, tol=1e-3,
                            ubd_midpt_fix=0, ubd_local_solve=0,
                            ubd_provided=-1338.2471283376406)


def poutil():
    from NSPLIB.src.instances.poutil.poutil_SP import const_model
    m = _cz_model(const_model())
    return m, 'gurobi', dict(max_iter=1e8, max_time=3600 * 12, tol=1e-3,
                             ubd_midpt_fix=1, ubd_local_solve=1,ubd_provided=266187.5332404778)


def process():
    from NSPLIB.src.instances.process.process_SP import const_model
    m = _cz_model(const_model())
    return m, 'baron', dict(max_iter=1e8, max_time=DAY, tol=1e-3,
                            ubd_midpt_fix=0, ubd_local_solve=0,
                            ubd_provided=-1126.4218270121305)


MODELS = {f.__name__: f for f in (crude, ex844, fleccs, pooling, poutil, process)}
VARIANTS = ('obbt', 'noobbt')


def main():
    if len(sys.argv) != 3 or sys.argv[1] not in MODELS or sys.argv[2] not in VARIANTS:
        sys.exit(f"usage: python run_obbt_compare.py <{'|'.join(MODELS)}> "
                 f"<{'|'.join(VARIANTS)}>")
    name, variant = sys.argv[1], sys.argv[2]

    m, solver, solve_args = MODELS[name]()
    if 'MAX_TIME' in os.environ:
        solve_args['max_time'] = float(os.environ['MAX_TIME'])

    print(f"model {name}, variant {variant}, solver {solver}, {solve_args}", flush=True)
    alg = CaoZavalaAlgo(m, solver=solver, bt_init=variant == 'obbt',
                        bt_method='scenario', bt_rounds=1)
    alg.solve(**solve_args)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f'{name}_{variant}.pkl'
    with open(out, 'wb') as f:
        dill.dump(alg, f)
    print(f"saved {out}")


if __name__ == '__main__':
    main()
