#!/bin/bash
# Reco-truth semantic-segmentation pipeline: submits the CPU part and, chained afterok, the GPU part.
#   STUDY=<output dir> FILES=<i3 file list> [options] bash run_recotruth.sh [cpu|gpu|all]
# options (environment; defaults in brackets):
#   NFILES [30] PER_BLOCK [10] NPAR [3]        files, files per extract.py block, blocks in parallel (test partition, -c 3)
#   FLAVOURS [numu] INTERACTIONS [cc]          extract.py selection (comma lists: numu,nue,nutau / cc,nc); EXTRACT_ARGS extra flags
#   PULSES [srt] PARTS [4] MATCH_ARGS          match.py: srt | all reco pulses, hits files per sample, extra flags (e.g. --pe-win -30 8)
#   R [5] LABELS [topology] MAXN [512]         nodes: 5 = one DOM per node, 0 = one pulse per node; pf_nodes.py --labels (lephad for e / tau)
#   TAG [scratch] INIT LR EPOCHS [80] PATIENCE [12] HOLDOUT [5] TRAIN_ARGS   pf_maskformer.py training
set -euo pipefail
: "${STUDY:?set STUDY}" "${FILES:?set FILES}"
RT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); WHAT=${1:-all}
export REPO=$(cd "$RT/.." && pwd)   # repository root, used by the sbatch scripts
STUDY=$(realpath -m "$STUDY"); FILES=$(realpath "$FILES"); export STUDY FILES; mkdir -p $STUDY/logs
if [[ $WHAT == cpu || $WHAT == all ]]; then
  C=$(sbatch --parsable --export=ALL -o $STUDY/logs/%x_%j.out $RT/recotruth_cpu.sbatch); echo "cpu job $C"; sleep 1
fi
if [[ $WHAT == gpu || $WHAT == all ]]; then
  DEP=""; [ -n "${C:-}" ] && DEP="--dependency=afterok:$C"
  G=$(sbatch --parsable --export=ALL $DEP -o $STUDY/logs/%x_%j.out $RT/recotruth_gpu.sbatch); echo "gpu job $G"
fi
