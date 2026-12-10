#!/bin/bash
#SBATCH -J l2_smoke
#SBATCH -p shared
#SBATCH -c 1
#SBATCH --mem 24G
#SBATCH -t 0-02:00:00
#SBATCH --array=0-2
# L2 plan timing test: task 0 = 1 LI L2 file 22703 CC (low E), 1 = 22715 NC (high E), 2 = 3 stage-3 MuonGun files -> l2/smoke/
# REPO = root of this repository (code; export it before sbatch); W = working / data directory on FASRC
REPO=${REPO:?export REPO=<repository root>}
set -euo pipefail
W=/n/home02/aburgosmondejar/IceCube/Antikt/WhaT; cd $W; mkdir -p l2/smoke
source /n/home02/aburgosmondejar/IceCube/Antikt/coinc_siren/icetray_env.sh
case $SLURM_ARRAY_TASK_ID in
  0) L=$REPO/study2_what/lists_l2/li_22703_CC.txt; N=1;; 1) L=$REPO/study2_what/lists_l2/li_22715_NC.txt; N=1;; 2) L=$REPO/study2_what/lists_l2/s3_mg.txt; N=3;;
esac
/usr/bin/time -v $ICETRAY_SHELL python $REPO/study2_what/extract_what.py --list $L --first 0 --n $N --seed 7 --out l2/smoke/t$SLURM_ARRAY_TASK_ID.npz 2>&1 | grep -v NOTICE | grep -E "wrote|Maximum resident|Elapsed|Error|error" 
