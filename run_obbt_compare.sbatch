#!/bin/bash
#SBATCH -Jobbt_compare
#SBATCH --array=0-9                                    # 5 models x (obbt, noobbt), one job each
#SBATCH --account=gts-jscott319
#SBATCH -N1 --ntasks-per-node=1      # solves are serial; the extra cores are for Gurobi threads
#SBATCH --mem-per-cpu=8G
#SBATCH -t8:30:00                                     # solver limit is 8 h, plus model build and OBBT
#SBATCH -qinferno
#SBATCH --output=/storage/project/r-jscott319-0/jyang872/decomp_srun/obbt_compare/slurm_%A_%a.out   # SLURM prolog/epilog; the folder must exist before sbatch
#SBATCH --signal=B:USR1@300                          # warn the batch script 5 min before the walltime ends
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=jyang872@gatech.edu

# usage (can be submitted from any folder):
#   sbatch run_obbt_compare.sbatch                    all 10 jobs
#   sbatch --array=0-3 run_obbt_compare.sbatch      ex722 5s and 20s only
#   sbatch --array=8,9 run_obbt_compare.sbatch      one model only (here process_40s)
#   MAX_TIME=300 sbatch -t1:00:00 run_obbt_compare.sbatch      short trial of all 10
# create the output folder once before the first submit (SLURM does not create it):
#   mkdir -p /storage/project/r-jscott319-0/jyang872/decomp_srun/obbt_compare
#
# output in decomp_srun/obbt_compare: <model>_with.{out,pkl} (OBBT) and
# <model>_without.{out,pkl} (no OBBT), e.g. ex722_5s_with.out, ex722_5s_without.pkl
#
# array ids:       obbt  noobbt
#   ex722_5s          0       1     (all match the C++ problem library
#   ex722_20s         2       3      in fuzzy-tribble)
#   ex844_20s         4       5
#   process_20s       6       7
#   process_40s       8       9

MODELS=(ex722_5s ex722_20s ex844_20s process_20s process_40s)
VARIANTS=(obbt noobbt)
MODEL=${MODELS[$((SLURM_ARRAY_TASK_ID / 2))]}
VARIANT=${VARIANTS[$((SLURM_ARRAY_TASK_ID % 2))]}
if [ "$VARIANT" = obbt ]; then LABEL=with; else LABEL=without; fi

module load anaconda3
conda activate pyomo-binder
export PATH="/storage/home/hcoda1/3/jyang872/r-jscott319-0/privatemodule/baron:$PATH"   # baron and baronlice.txt
export OBBT_OUT=/storage/project/r-jscott319-0/jyang872/decomp_srun/obbt_compare   # where the .out/.pkl files go
mkdir -p "$OBBT_OUT"
cd /storage/project/r-jscott319-0/jyang872/decomp   # project folder, not the submit directory
which python baron
LOG="$OBBT_OUT/${MODEL}_${LABEL}.out"
echo "job ${SLURM_ARRAY_TASK_ID}: ${MODEL} ${VARIANT}, log ${LOG}"
# run python in the background and forward the warning to it, so that it can save the pkl
python -u run_obbt_compare.py "$MODEL" "$VARIANT" > "$LOG" 2>&1 &
PID=$!
trap 'echo "walltime warning, telling python to save" | tee -a "$LOG"; kill -USR1 $PID' USR1 TERM
wait $PID      # returns early when a trapped signal arrives
wait $PID      # wait for python to finish saving
