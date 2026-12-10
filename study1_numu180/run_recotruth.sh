#!/bin/bash
# Study 1: reco-truth matched segmentation.  Submits the CPU part and, after it (afterok), the GPU part.
#   STUDY=<output dir> FILES=<i3 file list> [options] bash run_recotruth.sh [cpu|gpu|all]
# Options (environment; defaults in brackets):
#   NFILES [30] PER_BLOCK [10] NPAR [3]        files, files per extract.py block, blocks in parallel
#   FLAVOURS [numu] INTERACTIONS [cc]          extract.py selection (comma lists: numu,nue,nutau / cc,nc); EXTRACT_ARGS: more flags
#   PULSES [srt] PARTS [4]                     match.py: srt | all reco pulses, hits files per sample; MATCH_ARGS: more flags
#   R [5] LABELS [topology] MAXN [512]         nodes: R 5 = one DOM per node, 0 = one pulse per node; pf_nodes.py --labels (lephad for nue / nutau)
#   TAG [scratch] INIT LR [5e-5] EPOCHS [80] PATIENCE [12] HOLDOUT [5]   pf_maskformer.py train; TRAIN_ARGS: more flags
set -euo pipefail
: "${STUDY:?set STUDY}" "${FILES:?set FILES}"
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); WHAT=${1:-all}
export REPO=$(cd "$HERE/.." && pwd)   # repository root: the sbatch scripts take maskformer/ from it
STUDY=$(realpath -m "$STUDY"); FILES=$(realpath "$FILES"); export STUDY FILES; mkdir -p $STUDY/logs
if [[ $WHAT == cpu || $WHAT == all ]]; then
  C=$(sbatch --parsable --export=ALL -o $STUDY/logs/%x_%j.out $HERE/recotruth_cpu.sbatch); echo "cpu job $C"; sleep 1
fi
if [[ $WHAT == gpu || $WHAT == all ]]; then
  DEP=""; [ -n "${C:-}" ] && DEP="--dependency=afterok:$C"
  G=$(sbatch --parsable --export=ALL $DEP -o $STUDY/logs/%x_%j.out $HERE/recotruth_gpu.sbatch); echo "gpu job $G"
fi
