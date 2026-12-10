#!/bin/bash
#SBATCH -J l2_cpu
#SBATCH -p shared
#SBATCH -c 2
#SBATCH --mem 32G
#SBATCH -t 0-04:00:00
# L2 plan, CPU prep after run_l2_match.sbatch:
#   step 1: share_hist.py (muon share per event / per pulse, LI Level2 vs run1 LI stage-3 test) -> l2/share_hist.{png,md}
#   step 2 input: dom_clusters R5 on l2/npz -> link_li.py (unique stems npz_li/, clusters_li/) -> pf_nodes nuvsmu -> l2/mf_nodes_R5_li
#   step 3 input: s3_parquet_hits.py (Alex's v7 stage-3 SRTInIcePulses + our truth) for the run1 LI test events
#                 -> l2/s3/npz_li -> dom_clusters + pf_nodes -> l2/s3/mf_nodes_R5_li
# REPO = root of this repository (code; export it before sbatch); W = working / data directory on FASRC
REPO=${REPO:?export REPO=<repository root>}
set -euo pipefail
W=/n/home02/aburgosmondejar/IceCube/Antikt/WhaT; MF=$REPO/maskformer; S3=$REPO/common; L2=$W/l2; MAXN=${MAXN:-512}
unset PYTHONPATH; source ~/envs/neptune/bin/activate; cd $L2
python $REPO/study2_what/share_hist.py --npz "$L2/npz/*_part_*.npz" --label "LI Level2" --npz "$W/run1/npz_li_test/*_part_*.npz" --label "LI stage 3 (run1 test)" --out $L2/share_hist
python $S3/dom_clusters.py --npz "npz/*_part_*.npz" --out clusters --R 5 | tail -1
python $REPO/study2_what/link_li.py --study $L2
python $MF/pf_nodes.py --npz "npz_li/*_part_*.npz" --clusters clusters_li --R 5 --labels nuvsmu --max-nodes $MAXN --out mf_nodes_R5_li --overwrite | tail -3
mkdir -p s3; cd s3
python $REPO/study2_what/s3_parquet_hits.py --lists $REPO/study2_what/lists/li_*.txt --truth "$W/run1/npz_li_test/*_part_*.npz" --out npz_li
for X in li; do
  python $S3/dom_clusters.py --npz "npz_$X/*_part_*.npz" --out clusters_$X --R 5 | tail -1
  python $MF/pf_nodes.py --npz "npz_$X/*_part_*.npz" --clusters clusters_$X --R 5 --labels nuvsmu --max-nodes $MAXN --out mf_nodes_R5_$X --overwrite | tail -3
done
echo "l2 cpu done $(date +%T)"
