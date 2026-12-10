#!/bin/bash
#SBATCH -J l2_score
#SBATCH -p shared
#SBATCH -c 1
#SBATCH --mem 24G
#SBATCH -t 0-06:00:00
#SBATCH --array=0-1
# L2 plan scoring: seg_vs_truth + dom_report per eval dir (task 0: Level2 holdout test, 1: stage-3 LI);
# REPORT=1 (no array): s3_report.py -> l2/s3_report.{md,png} + report_nuvsmu on the Level2 holdout
# REPO = root of this repository (code; export it before sbatch); W = working / data directory on FASRC
REPO=${REPO:?export REPO=<repository root>}
set -euo pipefail
W=/n/home02/aburgosmondejar/IceCube/Antikt/WhaT; MF=$REPO/maskformer; L2=$W/l2
unset PYTHONPATH; source ~/envs/neptune/bin/activate; cd $L2
if [ "${REPORT:-0}" = 1 ]; then
  python $REPO/study2_what/s3_report.py --li-run s3/mf_nodes_R5_li/l2_scratch --li-npz s3/npz_li --label "(trained on LI Level2)" --out $L2/s3_report
  python $REPO/study2_what/report_nuvsmu.py --run mf_nodes_R5_li/run_scratch --npz-dir npz_li --label "LI Level2 scratch, holdout" || true
  exit 0
fi
case $SLURM_ARRAY_TASK_ID in
  0) RUN=mf_nodes_R5_li/run_scratch; N=mf_nodes_R5_li; NPZ=npz_li; CL=clusters_li;;
  1) RUN=s3/mf_nodes_R5_li/l2_scratch; N=s3/mf_nodes_R5_li; NPZ=s3/npz_li; CL=s3/clusters_li;;
esac
python $MF/seg_vs_truth.py --run $RUN --nodes $N --npz-dir $NPZ --clusters $CL --R 5 --max-nodes 512 | tail -n 25
python $MF/dom_report.py --run $RUN --npz-dir $NPZ | tail -n 8 || true
echo "done $RUN $(date +%T)"
