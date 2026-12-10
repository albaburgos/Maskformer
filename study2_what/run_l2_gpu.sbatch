#!/bin/bash
#SBATCH -J l2_gpu
#SBATCH --account=arguelles_delgado_lab
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem 48G
#SBATCH -t 0-06:00:00
# L2 plan step 2 + 3 (GPU): train MaskFormer nuvsmu from scratch on LI Level2 (l2/mf_nodes_R5_li, holdout event % 5: 0 test, 1 val)
# -> l2/mf_nodes_R5_li/run_scratch; then inference (eval --holdout 0 --val-frac 0 = every event) on Alex's stage-3 events
# -> l2/s3/mf_nodes_R5_li/l2_scratch
# REPO = root of this repository (code; export it before sbatch); W = working / data directory on FASRC
REPO=${REPO:?export REPO=<repository root>}
set -euo pipefail
W=/n/home02/aburgosmondejar/IceCube/Antikt/WhaT; MF=$REPO/maskformer; L2=$W/l2; TL=${TL:-5}
module purge; module load python; module load cuda 2>/dev/null || true; unset PYTHONPATH; source ~/envs/neptune/bin/activate; export PYTHONUNBUFFERED=1
cd $L2
parts() { ls $1 | sed -n 's/^nodes_.*_part_\([0-9]*\)\.npz$/\1/p' | sort -u | tr '\n' ' '; }
python $MF/pf_maskformer.py train --nodes mf_nodes_R5_li --tag scratch --holdout 5 --epochs ${EPOCHS:-80} --patience ${PATIENCE:-12} --time-limit $TL --write-nodes
for X in li; do
  R=s3/mf_nodes_R5_$X/l2_scratch; mkdir -p $R; cp mf_nodes_R5_li/run_scratch/model_best.pt $R/
  python $MF/pf_maskformer.py eval --run $R --nodes s3/mf_nodes_R5_$X --holdout 0 --val-frac 0 --test-parts $(parts s3/mf_nodes_R5_$X) --write-nodes
done
echo "l2 gpu done $(date +%T)"
