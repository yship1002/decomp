#!/bin/bash
#SBATCH -Jcz_adapt
#SBATCH --account=gts-jscott319
#SBATCH -N1 --ntasks-per-node=1
#SBATCH --cpus-per-task=1             # sequential: one BARON solve at a time
#SBATCH --mem-per-cpu=8G
#SBATCH -t24:00:00                    # root: 5 rounds x 3 solves (~0.6 h); every other node 3 solves, <= 900 s
#SBATCH -qinferno
#SBATCH --signal=TERM@60
#SBATCH --output=/storage/project/r-jscott319-0/jyang872/decomp_srun/fit_hs/%x_%j.out
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=jyang872@gatech.edu

# Cao & Zavala branch and bound on EDUnits_nocp_rcf6 with the data-driven h_s (alpha = 0), see hs_fit.py.
# Every first-stage node runs ROUNDS rounds (3 BARON solves + 1 small LP each); the children start from
# the parent's best weights; the node bound is the best round (and at least the parent's bound).
# Nothing is checkpointed, but every round is appended to the data files as soon as it is done, so
# a job cut by the wall time still leaves rounds.csv, rounds.jsonl, nodes.jsonl and pool.json.
#
#   sbatch cz_adapt.sbatch                                  # root 5 rounds, every other node 1 solve + 1 refit,
#                                                           # 30 iterations in total
#   sbatch --export=ALL,ROUNDS=10,ITERS=0 cz_adapt.sbatch   # root node only, 10 rounds
#
# Once, on a login node (Slurm does not create the output folder; without it the job writes nothing):
#   mkdir -p /storage/project/r-jscott319-0/jyang872/decomp_srun/fit_hs
#   module load anaconda3; conda activate pyomo-binder; python -m pip install "pyomo>=6.9"
# BARON must be reachable as `baron`; the preflight below stops the job if not.
set -eo pipefail

ROUNDS=${ROUNDS:-5}                   # rounds per first-stage node (the first uses the parent's weights)
ITERS=${ITERS:-30}                    # branch-and-bound iterations after the root
FULL_ITERS=${FULL_ITERS:-0}           # iterations whose nodes get ROUNDS rounds (0 = only the root); later nodes: 1 solve, weights refit once,
                                      # an update whose bound is below the parent's is discarded
SUB_SECONDS=${SUB_SECONDS:-300}       # BARON time limit per subproblem (pyomo kills the process at +120 s)
CODE=/storage/project/r-jscott319-0/jyang872/decomp
OUTROOT=/storage/project/r-jscott319-0/jyang872/decomp_srun/fit_hs     # all output of the job goes here

module load anaconda3
conda activate pyomo-binder
export OMP_NUM_THREADS=1
export PYTHONPATH=$CODE
export PYTHONUNBUFFERED=1

# the repo's logs go to ./src/*.log relative to the working directory: use a folder per job
RUN=$OUTROOT/adapt_${SLURM_JOB_ID}
mkdir -p "$RUN/src"
cd "$RUN"
echo "run folder $RUN; rounds $ROUNDS; iterations $ITERS (full refit in first $FULL_ITERS); subproblem limit $SUB_SECONDS s"

# fail early if the solver or a file is missing
python - <<'PY'
import pyomo, pyomo.environ as pyo
print('pyomo', pyomo.version.version)
assert pyo.SolverFactory('baron').available(), 'baron not available'
import hs_fit, run_cz_adapt
from NSPLIB.src.instances.EDUnits_nocp_rcf6 import EDUnits_nocp_rcf6 as p
sto = p.const_model()
print('feed and root box:', p.feed_and_root(sto.source_model, sto.y_bound))
print('preflight ok')
PY

python "$CODE/run_cz_adapt.py" $ROUNDS $ITERS $SUB_SECONDS "$RUN/out" $FULL_ITERS
