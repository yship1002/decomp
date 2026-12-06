#!/bin/bash
#SBATCH -Jobbt_compare
#SBATCH --array=0-9                                    # 5 models x (obbt, noobbt), one job each
#SBATCH --account=gts-jscott319
#SBATCH -N1 --ntasks-per-node=1      # solves are serial; the extra cores are for Gurobi threads
#SBATCH --mem-per-cpu=8G
#SBATCH -t8:30:00                                     # solver limit is 8 h, plus model build and OBBT
#SBATCH -qinferno
#SBATCH --output=/storage/project/r-jscott319-0/jyang872/decomp_srun/%x_%A_%a.out
#SBATCH --signal=B:USR1@300                          # warn the batch script 5 min before the walltime ends
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=jyang872@gatech.edu

# usage (can be submitted from any folder):
#   sbatch run_obbt_compare.sbatch                    all 10 jobs
#   sbatch --array=8,9 run_obbt_compare.sbatch      one model only (here tanksize)
#   MAX_TIME=300 sbatch -t1:00:00 run_obbt_compare.sbatch      short trial of all 10
#
# array ids:       obbt  noobbt
#   crude             0       1
#   ex844             2       3
#   pooling           4       5
#   process           6       7
#   tanksize          8       9

MODELS=(crude ex844 pooling process tanksize)
VARIANTS=(obbt noobbt)
MODEL=${MODELS[$((SLURM_ARRAY_TASK_ID / 2))]}
VARIANT=${VARIANTS[$((SLURM_ARRAY_TASK_ID % 2))]}

module load anaconda3
conda activate pyomo-binder
export PATH="/storage/home/hcoda1/3/jyang872/r-jscott319-0/privatemodule/baron:$PATH"   # baron and baronlice.txt
export OBBT_OUT=/storage/project/r-jscott319-0/jyang872/decomp_srun   # where the .pkl files go
mkdir -p "$OBBT_OUT"
cd /storage/project/r-jscott319-0/jyang872/decomp   # project folder, not the submit directory
which python baron
echo "job ${SLURM_ARRAY_TASK_ID}: ${MODEL} ${VARIANT}"
# run python in the background and forward the warning to it, so that it can save the pkl
python -u run_obbt_compare.py "$MODEL" "$VARIANT" &
PID=$!
trap 'echo "walltime warning, telling python to save"; kill -USR1 $PID' USR1 TERM
wait $PID      # returns early when a trapped signal arrives
wait $PID      # wait for python to finish saving
