from NSPLIB.src.instances.crude_selection.crude_selection import const_model
from src.models.cz_model import CaoZavalaModel, CaoZavalaAlgo
import dill
import numpy as np
def main():
    from NSPLIB.src.instances.crude_selection.crude_selection import const_model
    eps=0.5
    sto_m = const_model()
    m = CaoZavalaModel.from_sto_m(sto_m)
    m.build()
    binary_ys = [f'pickCrude[{i}]' for i in range(1, 10 + 1)]
    binary_y_val = {y: 0 for y in binary_ys}
    binary_y_val['pickCrude[2]'] = 1
    binary_y_val['pickCrude[3]'] = 1
    binary_y_val['pickCrude[4]'] = 1
    binary_y_val['pickCrude[8]'] = 1
    binary_y_val['pickCrude[10]'] = 1
    m.fix_binary_y(binary_y_val)
    updated_y_bound=m.y_bound
    alg=CaoZavalaAlgo(m,solver="baron")
    alg.solve(max_iter=1e5, max_time=3600*24, tol=1e-4,ubd_local_solve=1,ubd_midpt_fix=0,ubd_provided=-18350.146929613762)
    with open('/storage/home/hcoda1/3/jyang872/p-jscott319-0/crude_selection.pkl', 'wb') as f:
        dill.dump(alg, f)
if __name__ == '__main__':
    main()