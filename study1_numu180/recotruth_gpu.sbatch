#!/bin/bash
#SBATCH --job-name=rt_gpu
#SBATCH --account=arguelles_delgado_lab
#SBATCH --partition=gpu_test
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=0-04:00
# Study 1, GPU part (submitted by run_recotruth.sh, after the CPU part): train pf_maskformer.py (run TAG, from scratch unless INIT is
# set) -> seg_vs_truth.py -> training curves.
set -euo pipefail
: "${STUDY:?}" "${REPO:?}"
MF=$REPO/maskformer; RT=$MF/recotruth
R=${R:-5}; TAG=${TAG:-scratch}; ND=$STUDY/mf_nodes_R$R
module purge; module load python; module load cuda 2>/dev/null || true; source ~/envs/neptune/bin/activate; export PYTHONUNBUFFERED=1
INITARG=""; [ -n "${INIT:-}" ] && INITARG="--init $INIT --lr ${LR:-5e-5}"
python $MF/pf_maskformer.py train --nodes $ND --tag $TAG --holdout ${HOLDOUT:-5} --epochs ${EPOCHS:-80} --patience ${PATIENCE:-12} $INITARG ${TRAIN_ARGS:-}
CL=""; [ "$R" != 0 ] && CL="--clusters $STUDY/clusters"
python $MF/seg_vs_truth.py --run $ND/run_$TAG --npz-dir $STUDY/npz $CL --R $R --no-plots
python $RT/plots.py curves $ND/run_$TAG --out $STUDY/train_curves_$TAG.png --title "${CURVES_TITLE:-MaskFormer segmentation on reco pulses, $(basename $STUDY), $TAG}"
echo "gpu done $(date +%H:%M:%S)"
