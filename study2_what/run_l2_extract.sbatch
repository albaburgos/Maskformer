#!/bin/bash
#SBATCH -J l2_ext
#SBATCH -p shared
#SBATCH -c 1
#SBATCH --mem 8G
#SBATCH -t 0-02:00:00
# L2 plan step 1: one LI Level2 file per task (tasks_l2.txt line SLURM_ARRAY_TASK_ID + 1), every InIceSplit split with >= 8 SRT DOMs,
# truth from the MCPE ParticleIDMap -> l2/dump/<list>_<n>.npz.  Smoke 843002: low-E file 760 splits 50 s 0.9 GB, high-E 22715 NC 41 splits 4 min 3 GB.
# REPO = root of this repository (code; export it before sbatch); W = working / data directory on FASRC
REPO=${REPO:?export REPO=<repository root>}
set -euo pipefail
W=/n/home02/aburgosmondejar/IceCube/Antikt/WhaT; cd $W; D=$W/l2/dump; mkdir -p $D
read L F < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" $REPO/study2_what/tasks_l2.txt)
OUT=$D/${L}_$(printf %03d $F).npz; [ -f $OUT ] && { echo "$OUT exists"; exit 0; }
source /n/home02/aburgosmondejar/IceCube/Antikt/coinc_siren/icetray_env.sh
$ICETRAY_SHELL python $REPO/study2_what/extract_what.py --list $REPO/study2_what/lists_l2/$L.txt --first $F --n 1 --seed $((5000 + SLURM_ARRAY_TASK_ID)) --out $OUT.tmp.npz 2>&1 | grep -v NOTICE
mv $OUT.tmp.npz $OUT
