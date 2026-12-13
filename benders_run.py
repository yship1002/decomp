"""
Run the global-solver Benders decomposition (src/models/benders_model.py).

    python benders_run.py <module> [max_iter] [n_scen]

e.g.  python benders_run.py illustrative_examples.linear_3
      python benders_run.py process.process_cpp 20 3
"""
import sys
import importlib

from src.models.benders_model import BendersAlgo

if __name__ == '__main__':
    module = importlib.import_module('NSPLIB.src.instances.' + sys.argv[1])
    max_iter = int(sys.argv[2]) if len(sys.argv) > 2 else 50
    kw = {'n_scen': int(sys.argv[3])} if len(sys.argv) > 3 else {}

    alg = BendersAlgo(module.const_model(**kw), solver='baron')
    r = alg.solve(max_iter=max_iter, tol=1e-3, max_time=3600, baron_maxtime=60,
                  baron_epsr=1e-6, baron_epsa=1e-6, baron_feastol=1e-6)
    print(f"\nstatus {r['status']}  LBD {r['lbd']:.6g}  UBD {r['ubd']:.6g}  "
          f"solves {r['n_solves']}  wall {r['wall_time_s']:.1f} s")
    print("best y:", r['best_y'])
