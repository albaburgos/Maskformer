#!/bin/bash
#SBATCH -J l2_match
#SBATCH -p shared
#SBATCH -c 1
#SBATCH --mem 16G
#SBATCH -t 0-02:00:00
#SBATCH --array=0-17
# L2 plan step 1b: match_what.py per stream (streams_l2.txt) on the LI Level2 dumps -> l2/npz/<sample>_<stream>_part_*.npz, l2/report_<stream>.md
# (all events kept: --max-per-stream 0; largest stream dump 285 MB compressed -> ~4 GB RSS)
# REPO = root of this repository (code; export it before sbatch); W = working / data directory on FASRC
REPO=${REPO:?export REPO=<repository root>}
set -euo pipefail
W=/n/home02/aburgosmondejar/IceCube/Antikt/WhaT; S=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" $REPO/study2_what/streams_l2.txt)
unset PYTHONPATH; source ~/envs/neptune/bin/activate
python $REPO/study2_what/match_what.py --dumps "$W/l2/dump/${S}_*.npz" --out $W/l2 --parts 4 --max-per-stream 0 --tag $S
