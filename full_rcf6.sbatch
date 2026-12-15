#!/bin/bash
#SBATCH -Jfull_rcf6
#SBATCH --account=gts-jscott319
#SBATCH -N1 --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=8G
#SBATCH -t08:00:00
#SBATCH -qinferno
#SBATCH --signal=TERM@60
#SBATCH --output=/storage/project/r-jscott319-0/jyang872/decomp_srun/%x_%j.out
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=jyang872@gatech.edu

# BARON on the full-space EDUnits_nocp_rcf6 model (no decomposition), plain objective.
#   sbatch full_rcf6.sbatch
set -eo pipefail

CODE=/storage/project/r-jscott319-0/jyang872/decomp
LIMIT_SECONDS=27000                   # 7.5 h of the 8 h wall time
GAP=1e-3                              # relative gap

module load anaconda3
conda activate pyomo-binder
export OMP_NUM_THREADS=1
export PYTHONPATH=$CODE
export PYTHONUNBUFFERED=1
cd "$CODE"

python - <<'PY'
import pyomo.environ as pyo
assert pyo.SolverFactory('baron').available(), 'baron not available'
print('baron ok')
PY

python run_full_rcf6.py $LIMIT_SECONDS $GAP
