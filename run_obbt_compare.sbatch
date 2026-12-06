#!/bin/bash
#SBATCH -Jobbt_compare
#SBATCH --array=0-11                                   # 6 models x (obbt, noobbt), one job each
#SBATCH --account=gts-jscott319
#SBATCH -N1 --ntasks-per-node=1      # solves are serial; the extra cores are for Gurobi threads
#SBATCH --mem-per-cpu=8G
#SBATCH -t8:00:00                                     # longest solver limit is 24 h
#SBATCH -qinferno
#SBATCH --output=/storage/project/r-jscott319-0/jyang872/decomp_srun/%x_%A_%a.out
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=jyang872@gatech.edu

# usage (can be submitted from any folder):
#   sbatch run_obbt_compare.sbatch                    all 12 jobs
#   sbatch --array=10,11 run_obbt_compare.sbatch      one model only (here process)
#   MAX_TIME=300 sbatch -t1:00:00 run_obbt_compare.sbatch      short trial of all 12
#
# array ids:       obbt  noobbt
#   crude             0       1
#   ex844             2       3
#   fleccs            4       5
#   pooling           6       7
#   poutil            8       9
#   process          10      11

MODELS=(crude ex844 fleccs pooling poutil process)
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
python -u run_obbt_compare.py "$MODEL" "$VARIANT"
