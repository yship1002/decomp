from NSPLIB.src.instances.pooling_contract_selection.pooling import const_model
from src.models.cz_model import CaoZavalaModel, CaoZavalaAlgo
from src.analyses.convergence_analysis import HausdorffAnalyzer
import dill
def main():
    eps=3
    # create StochasticModel instance
    sto_m = const_model()

    # create CaoZavalaModel instance from sto_m
    m = CaoZavalaModel.from_sto_m(sto_m)
    # build the model
    m.build()

    # declare binary first-stage variables
    binary_ys = ['lambd[1]', 'lambd[2]', 'lambd[3]', 'lambd[4]', 'lambd[5]', 'theta[1]', 'theta[2]', 'theta[3]', 'theta[4]']

    binary_y_val = {y: 0 for y in binary_ys}
    binary_y_val['lambd[1]'] = 1
    binary_y_val['lambd[2]'] = 1
    binary_y_val['lambd[5]'] = 1
    binary_y_val['theta[1]'] = 1
    binary_y_val['theta[4]'] = 1
    m.fix_binary_y(binary_y_val)

    pooling_obj=-1338.2471283376406

    alg = CaoZavalaAlgo(m, solver='baron')
    alg.solve(max_iter=1e8, max_time=3600*24, tol=1e-3,ubd_midpt_fix=0,ubd_local_solve=0,ubd_provided=-1338.2471283376406) #JY:relative tolerance
    with open('/storage/home/hcoda1/3/jyang872/p-jscott319-0/pooling.pkl', 'wb') as f:
        dill.dump(alg, f)
if __name__ == '__main__':
    main()