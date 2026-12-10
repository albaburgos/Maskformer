#!/bin/bash
#SBATCH -J rt_cpu
#SBATCH -p test
#SBATCH -c 3
#SBATCH --mem 16G
#SBATCH -t 0-06:00:00
#SBATCH --exclude=holy8a30406,holy7c18307,holy7c18306
# Reco-truth pipeline, CPU part (submit through run_recotruth.sh): extract.py blocks (NPAR at a time, finished blocks skipped) ->
# match.py -> plots pe / share -> DOM clusters (R = 5) -> pf_nodes.py.  Configuration from the environment (see run_recotruth.sh).
set -euo pipefail
: "${STUDY:?}" "${FILES:?}"
# REPO = root of this repository (code), exported by run_recotruth.sh
RT=${REPO:?}/common/recotruth; MF=$REPO/maskformer; S3=$REPO/common
NFILES=${NFILES:-30}; PER_BLOCK=${PER_BLOCK:-10}; NPAR=${NPAR:-3}; FLAVOURS=${FLAVOURS:-numu}; INTERACTIONS=${INTERACTIONS:-cc}
PULSES=${PULSES:-srt}; PARTS=${PARTS:-4}; R=${R:-5}; LABELS=${LABELS:-topology}; MAXN=${MAXN:-512}; SEED0=${SEED0:-1000}
mkdir -p $STUDY/dump $STUDY/logs
source /n/home02/aburgosmondejar/IceCube/Antikt/coinc_siren/icetray_env.sh
NB=$(( (NFILES + PER_BLOCK - 1) / PER_BLOCK )); echo "study $STUDY: $NFILES files of $FILES in $NB blocks, $FLAVOURS $INTERACTIONS, pulses $PULSES, R $R, labels $LABELS"
for ((j = 0; j < NB; j++)); do
  OUT=$STUDY/dump/part_$(printf %03d $j).npz
  if [ -f $OUT ]; then echo "block $j done"; continue; fi
  N=$(( NFILES - j * PER_BLOCK < PER_BLOCK ? NFILES - j * PER_BLOCK : PER_BLOCK ))
  ( $ICETRAY_SHELL python $RT/extract.py --files $FILES --first $((j * PER_BLOCK)) --n $N --seed $((SEED0 + j)) --flavours $FLAVOURS \
      --interactions $INTERACTIONS --out $OUT ${EXTRACT_ARGS:-} 2>&1 | grep -v NOTICE; echo "block $j RC=${PIPESTATUS[0]}" ) > $STUDY/logs/extract_$j.out 2>&1 &
  while [ $(jobs -rp | wc -l) -ge $NPAR ]; do sleep 5; done
done
wait; grep -hs "RC=" $STUDY/logs/extract_*.out || true; ! grep -qs "RC=[1-9]" $STUDY/logs/extract_*.out
source ~/envs/neptune/bin/activate
python $RT/match.py --dumps "$STUDY/dump/part_*.npz" --out $STUDY --pulses $PULSES --parts $PARTS ${MATCH_ARGS:-} > $STUDY/logs/match.out
tail -12 $STUDY/report.md
python $RT/plots.py pe --dumps "$STUDY/dump/part_*.npz" --out $STUDY/pe_per_pulse.png
python $RT/plots.py share --labels $STUDY/labels.npz --out $STUDY/share_hist.png ${SHARE_NAMES:-}
if [ "$R" = 0 ]; then
  python $MF/pf_nodes.py --npz "$STUDY/npz/*_part_*.npz" --R 0 --labels $LABELS --max-nodes $MAXN --out $STUDY/mf_nodes_R0 --overwrite
else
  python $S3/dom_clusters.py --npz "$STUDY/npz/*_part_*.npz" --out $STUDY/clusters --R $R
  python $MF/pf_nodes.py --npz "$STUDY/npz/*_part_*.npz" --clusters $STUDY/clusters --R $R --labels $LABELS --max-nodes $MAXN --out $STUDY/mf_nodes_R$R --overwrite
fi
echo "cpu done $(date +%H:%M:%S)"
