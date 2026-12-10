"""
Compare CZ with and without scenario-wise OBBT at the root node.

Usage (from the project folder):
    python run_obbt_compare.py <model> <obbt|noobbt>

    model: crude, ex844, pooling, process, tanksize (original Python instances),
           ex722_5s, ex722_20s, ex844_20s, process_20s, process_40s
           (instances matching the C++ problem library in fuzzy-tribble)

The settings of every model are copied from its script in results/CZ, so the two
variants differ only in the root OBBT. Scenario OBBT always uses BARON, also for
the models whose branch and bound uses Gurobi.

Output: the log goes to stdout, the solved algorithm object to
<model>_with.pkl (obbt) or <model>_without.pkl (noobbt) in $OBBT_OUT
(default results_obbt/).

Set the environment variable MAX_TIME (seconds) to shorten a run for testing.
"""
import os
import signal
import sys
from pathlib import Path

import dill

from src.models.cz_model import CaoZavalaModel, CaoZavalaAlgo

OUT_DIR = Path(os.environ.get('OBBT_OUT', Path(__file__).resolve().parent / 'results_obbt'))
MAX_TIME = 3600 * 8


class OutOfTime(BaseException):
    """Raised by the signal handler shortly before SLURM kills the job."""


def _on_signal(signum, frame):
    raise OutOfTime(f'received signal {signum}')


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

    # a crude that is not picked has crudeQuantity = 0 (crudeQuantity <=
    # pickCrude * upper bound): fix it, so that OBBT and branching skip it
    y_bound = {k: list(v) for k, v in m.y_bound.items()}
    for i in range(1, 11):
        if binary_y_val[f'pickCrude[{i}]'] == 0:
            y_bound[f'crudeQuantity[{i}]'] = [0, 0]
    m.update_y_bound(y_bound)

    return m, 'baron', dict(max_iter=1e5, max_time=MAX_TIME, tol=1e-3,
                            ubd_local_solve=1, ubd_midpt_fix=0,
                            ubd_provided=-18350.146929613762)


def ex844():
    from NSPLIB.src.instances.ex8_4_4.ex8_4_4_SP import const_model
    m = _cz_model(const_model())
    return m, 'baron', dict(max_iter=1e8, max_time=MAX_TIME, tol=1e-3,
                            ubd_midpt_fix=0, ubd_local_solve=0,
                            ubd_provided=0.33272286571778786)


def pooling():
    from NSPLIB.src.instances.pooling_contract_selection.pooling import const_model
    m = _cz_model(const_model())

    binary_y_val = {f'lambd[{i}]': 0 for i in range(1, 6)}
    binary_y_val.update({f'theta[{i}]': 0 for i in range(1, 5)})
    for name in ('lambd[1]', 'lambd[2]', 'lambd[5]', 'theta[1]', 'theta[4]'):
        binary_y_val[name] = 1
    m.fix_binary_y(binary_y_val)

    return m, 'baron', dict(max_iter=1e8, max_time=MAX_TIME, tol=1e-3,
                            ubd_midpt_fix=0, ubd_local_solve=0,
                            ubd_provided=-1338.2471283376406)


def process():
    from NSPLIB.src.instances.process.process_SP import const_model
    m = _cz_model(const_model())
    return m, 'baron', dict(max_iter=1e8, max_time=MAX_TIME, tol=1e-3,
                            ubd_midpt_fix=0, ubd_local_solve=0,
                            ubd_provided=-1126.4218270121305)


def tanksize():
    from NSPLIB.src.instances.tanksize.tanksize import const_model
    m = _cz_model(const_model())
    return m, 'baron', dict(max_iter=1e8, max_time=MAX_TIME, tol=1e-3,
                            ubd_midpt_fix=1, ubd_local_solve=1,
                            ubd_provided=0.9030394623070541)


def _ex722(n_scen, ubd):
    # data as in the C++ Ex722Model; same settings as ex844 (continuous,
    # known UBD provided, no extra UBD solves). ubd: value from the C++
    # test.cpp comments (slightly below the BARON optimum of the Python model)
    from NSPLIB.src.instances.ex7_2_2.ex7_2_2 import const_model
    m = _cz_model(const_model(n_scen))
    return m, 'baron', dict(max_iter=1e8, max_time=MAX_TIME, tol=1e-3,
                            ubd_midpt_fix=0, ubd_local_solve=0,
                            ubd_provided=ubd)


def ex722_5s():
    return _ex722(5, -92551.4)


def ex722_20s():
    return _ex722(20, -37283.5)


def ex844_20s():
    # C++ Ex844Model (z1, z2, z3 first stage), not the GAMS ex8_4_4 above;
    # ubd: C++ test.cpp comment (BARON on the Python model: 748.4033)
    from NSPLIB.src.instances.ex8_4_4.ex8_4_4_cpp import const_model
    m = _cz_model(const_model(20))
    return m, 'baron', dict(max_iter=1e8, max_time=MAX_TIME, tol=1e-3,
                            ubd_midpt_fix=0, ubd_local_solve=0,
                            ubd_provided=748.34)


def _process_cpp(n_scen, ubd):
    # C++ ProcessModel (per-scenario price, beta*x4^2), not process_SP above;
    # same settings as process; ubd: C++ test.cpp comment
    from NSPLIB.src.instances.process.process_cpp import const_model
    m = _cz_model(const_model(n_scen))
    return m, 'baron', dict(max_iter=1e8, max_time=MAX_TIME, tol=1e-3,
                            ubd_midpt_fix=0, ubd_local_solve=0,
                            ubd_provided=ubd)


def process_20s():
    return _process_cpp(20, -4422.39)


def process_40s():
    return _process_cpp(40, -7264.69)


MODELS = {f.__name__: f for f in (crude, ex844, pooling, process, tanksize,
                                  ex722_5s, ex722_20s, ex844_20s,
                                  process_20s, process_40s)}
VARIANTS = ('obbt', 'noobbt')
# file name label of each variant
LABELS = {'obbt': 'with', 'noobbt': 'without'}


def main():
    if len(sys.argv) != 3 or sys.argv[1] not in MODELS or sys.argv[2] not in VARIANTS:
        sys.exit(f"usage: python run_obbt_compare.py <{'|'.join(MODELS)}> "
                 f"<{'|'.join(VARIANTS)}>")
    name, variant = sys.argv[1], sys.argv[2]

    m, solver, solve_args = MODELS[name]()
    if 'MAX_TIME' in os.environ:
        solve_args['max_time'] = float(os.environ['MAX_TIME'])

    solve_args['pseudo'] = True   # strong branching at the root + pseudo-cost branching

    print(f"model {name}, variant {variant}, solver {solver}, {solve_args}", flush=True)
    alg = CaoZavalaAlgo(m, solver=solver, bt_init=variant == 'obbt',
                        bt_method='scenario', bt_rounds=1)

    # SLURM warns shortly before the walltime ends (see the sbatch file); the
    # finally block then still writes the pkl with the state reached so far.
    signal.signal(signal.SIGUSR1, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f'{name}_{LABELS[variant]}.pkl'
    try:
        alg.solve(**solve_args)
    except OutOfTime as e:
        print(f"solve interrupted ({e}), saving the current state", flush=True)
    finally:
        # ignore further signals so that the dump is not interrupted
        signal.signal(signal.SIGUSR1, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        tmp = out.with_suffix('.pkl.tmp')
        with open(tmp, 'wb') as f:
            dill.dump(alg, f)
        tmp.replace(out)
        print(f"saved {out}", flush=True)


if __name__ == '__main__':
    main()
