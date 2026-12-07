#!/bin/bash
#SBATCH -Jed_points_ED_fsdof
#SBATCH --array=1-3                                    # array task id = scenario (1, 2, 3): three independent jobs, 10 CPUs each; use e.g. --array=1 for scenario 1 only
#SBATCH --account=gts-jscott319
#SBATCH -N1 --ntasks-per-node=1 --cpus-per-task=10     # sample_points_ED.py forks one worker per CPU (reads $SLURM_CPUS_PER_TASK)
#SBATCH --mem-per-cpu=8G
#SBATCH -t12:00:00                                    # keep equal to WALL_HOURS in sample_points_ED.py (the script stops cleanly 10 min before this limit); the run is RESUMABLE: if not finished, submit the same command again
#SBATCH -qinferno
#SBATCH --signal=TERM@60
#SBATCH --output=/storage/project/r-jscott319-0/jyang872/decomp_srun/%x_%A_%a.out
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=jyang872@gatech.edu

# usage:  sbatch sample_points_ED.sbatch                (all three scenarios on the SAME 100000 first-stage-feasible flowsheet points: W7 uniform,
#                                                        recycles N6 W6 N8 W8 log-uniform in their variable bounds; BARON 30 s per point, AbsConFeasTol 1e-6)
#         output: EDUnit_S<s>.{jsonl,progress} in OUT_DIR (sample_points_ED.py); copy the .jsonl to data/OMLT/ for train_feas_classifier.py
#         scenario 1 may need more than 12 h (about 6-7 s per point at 10 CPUs): when the job stops, submit the same command again, it resumes
#         sbatch --array=1 sample_points_ED.sbatch      (scenario 1 only)
#         MAX_POINTS=200 sbatch sample_points_ED.sbatch  (quick test: only the first 200 points; use a different SAMPLE_OUT so the test files are not mixed with the real run)
module load anaconda3
conda activate pyomo-binder
which python                                           # baron is called by absolute path (BARON_EXE in sample_points_ED.py)
cd /storage/project/r-jscott319-0/jyang872/decomp
python sample_points_ED.py ${SLURM_ARRAY_TASK_ID}
