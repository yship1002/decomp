#!/bin/bash
#SBATCH -Jcz_rcf6
#SBATCH --account=gts-jscott319
#SBATCH -N1 --ntasks-per-node=1
#SBATCH --cpus-per-task=1             # sequential: one scenario subproblem (BARON) at a time
#SBATCH --mem-per-cpu=8G
#SBATCH -t08:00:00
#SBATCH -qinferno
#SBATCH --signal=TERM@60
#SBATCH --output=/storage/project/r-jscott319-0/jyang872/decomp_srun/%x_%j.out
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=jyang872@gatech.edu

# The repo's Cao & Zavala branch and bound (CaoZavalaAlgo) on EDUnits_nocp (flowSplit >= 0.1),
# six first-stage variables, UBD given, scenario subproblems solved one after the other by BARON.
# The repo's CZ code has no checkpoint: if the job is cut by the wall time, only the log remains.
#
# Two runs, same script (each runs in its own folder, so their src/*.log files do not mix):
#   sbatch cz_rcf6.sbatch                                                    # salt-price term h_s in every scenario
#   sbatch -Jcz_rcf6_plain --export=ALL,MODE=plain cz_rcf6.sbatch            # plain objective
#
# Once, on a login node:
#   module load anaconda3; conda activate pyomo-binder; python -m pip install "pyomo>=6.9"
# BARON must be reachable as `baron` (module or PATH); the preflight below stops the job if not.
set -eo pipefail

MODE=${MODE:-hs}                      # hs | plain
CODE=/storage/project/r-jscott319-0/jyang872/decomp
BNB_SECONDS=23400                     # 6.5 h; a node can take up to 1 h (6 solves x 10 min), wall time is 8 h
SUB_SECONDS=600                       # BARON time limit per subproblem

case "$MODE" in
  hs)    FLAG="" ;;
  plain) FLAG="plain" ;;
  *) echo "MODE must be hs or plain, got '$MODE'"; exit 1 ;;
esac

module load anaconda3
conda activate pyomo-binder
export OMP_NUM_THREADS=1
export PYTHONPATH=$CODE
export PYTHONUNBUFFERED=1

# the repo's logs go to ./src/*.log relative to the working directory: use a folder per job
RUN=$CODE/runs/${MODE}_${SLURM_JOB_ID}
mkdir -p "$RUN/src"
cd "$RUN"
echo "mode $MODE; run folder $RUN"

# fail early if the solver or a file is missing
python - <<'PY'
import pyomo, pyomo.environ as pyo
print('pyomo', pyomo.version.version)
assert pyo.SolverFactory('baron').available(), 'baron not available'
import run_cz_rcf6
from NSPLIB.src.instances.EDUnits_nocp_rcf6 import EDUnits_nocp_rcf6 as p
sto = p.const_model()
print('feed and root box:', p.feed_and_root(sto.source_model, sto.y_bound))
print('preflight ok')
PY

python "$CODE/run_cz_rcf6.py" $BNB_SECONDS $SUB_SECONDS $FLAG
