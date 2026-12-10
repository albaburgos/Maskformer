# MaskFormer particle-flow segmentation for IceCube

A MaskFormer that splits the pulses of an IceCube event into the particles that made them (track / cascade, neutrino /
coincident muon). It is trained on reconstructed pulses whose truth comes from matching them to the simulated photo-electrons.
Code only: data, checkpoints and result reports are not in the repository.

## Layout

| path | content |
|---|---|
| `maskformer/` | the model and everything the studies share |
| `maskformer/recotruth/` | reco-truth matching: `extract.py` (icetray: MCPEs with particle ids, PMT simulation, reco pulses), `match.py` (MCPE -> MC pulse -> reco pulse, soft truth per reco pulse), `plots.py`, `export_event.py` |
| `maskformer/dom_clusters.py` | node label of every pulse: its DOM |
| `maskformer/pf_nodes.py` | hits files -> node files (node features, truth objects, incidence) |
| `maskformer/pf_maskformer.py` | the model: train / eval |
| `maskformer/seg_vs_truth.py`, `dom_report.py` | scores per pulse and per DOM |
| `maskformer/icetray_env.sh` | icetray environment of the extraction scripts |
| `study1_numu180/` | study 1: track / cascade segmentation of numu CC events (launchers) |
| `study2_what/` | study 2: coincident-muon removal on the WhaT stage-3 selection (its extraction, matching and reports) |

The studies hold only what is specific to them and take the rest from `maskformer/`. Every script documents its inputs,
outputs and options in its header.

## Pipeline

```
Level2 i3 files
  extract.py | extract_what.py   icetray   MCPEs with particle ids -> PMT simulation -> MC pulses, reco pulses   dump/*.npz
  match.py   | match_what.py     numpy     soft truth of every reco pulse                                        npz/<sample>_part_NNNN.npz
  dom_clusters.py                          node label of every pulse (not needed for pulse nodes, --R 0)         clusters/
  pf_nodes.py                              node features, truth objects, incidence                               mf_nodes_R<R>/nodes_*.npz
  pf_maskformer.py train | eval  PyTorch   particles per event: class, charge share per node, energy, direction  mf_nodes_R<R>/run_<tag>/
  seg_vs_truth.py                          per-pulse segmentation against the truth                              run_<tag>/seg_*
  dom_report.py                            per-DOM muon share (neutrino / muon runs)                             run_<tag>/dom_*
```

**Hits file** (`npz/<sample>_part_NNNN.npz`): `hits [P, 5]` (DOM x, y, z, time from the first pulse, charge), `hit_dom`,
`hit_frac [P, 3]` = share of the pulse's light from the charged lepton, the hadrons and other particles (NaN row = no MC
light), `offsets [N + 1]`, `sample`, event truth.

**Node file** (`nodes_<stem>.npz`): one node per DOM (`--R 5`) or per pulse (`--R 0`) with 20 features, the truth objects of
every event (class, energy, direction) and the incidence = share of every node's charge made by each object. The classes
come from `pf_nodes.py --labels`: `topology` (cascade, track), `lephad` (lepton, hadrons), `nuvsmu` (neutrino, muon).

## Requirements

- Extraction: icetray (cvmfs `py3-v4.3.0`, icetray `v1.11.1`; `source maskformer/icetray_env.sh`, then
  `$ICETRAY_SHELL python ...`), with pyarrow for the m1 parquets.
- Everything else: Python 3 with numpy, pandas, scipy, matplotlib, pyarrow and PyTorch >= 2.0; a GPU for the training.
- `maskformer/doms_xyz.npy`: DOM positions, `[5160, 3]` in metres, row `60 (string - 1) + om - 1`. Not in the repository.
- The paths are those of the FASRC cluster and must be changed to run elsewhere: `maskformer/icetray_env.sh`, the `#SBATCH`
  headers and environment lines of `study1_numu180/*.sbatch`, the MC directory in `study2_what/make_lists_l2.py`.

## Study 1: track / cascade segmentation of numu CC

    STUDY=<output dir> FILES=<list of Level2 i3 files> NFILES=180 PER_BLOCK=10 R=5 LABELS=topology \
      bash study1_numu180/run_recotruth.sh all

`run_recotruth.sh` submits `recotruth_cpu.sbatch` (extract -> match -> plots -> DOM clusters -> node files) and, after it,
`recotruth_gpu.sbatch` (train -> `seg_vs_truth.py` -> training curves). The options are environment variables, listed at
the top of `run_recotruth.sh`; `cpu` or `gpu` in the place of `all` submits one part only. The run of the study: 180 NuGen
numu files, CC interactions, SRTInIcePulses, one node per DOM, track and cascade objects, training from scratch.

## Study 2: coincident-muon removal on the WhaT stage-3 selection

The model is trained on LeptonInjector Level2 events (objects: neutrino, coincident muon) and applied to the events that
pass the stage-3 selection, read from the selection's own parquet files. The steps, with `MF=maskformer`, `S2=study2_what`
and a working directory `W`:

    # 1  extraction: one Level2 file per task; line i of tasks_l2.txt is "<list> <file index>" (a job array)
    read L F < <(sed -n "${i}p" $S2/tasks_l2.txt)
    $ICETRAY_SHELL python $S2/extract_what.py --list $S2/lists_l2/$L.txt --first $F --n 1 --seed $((4999 + i)) \
        --out $W/dump/${L}_$(printf %03d $F).npz
    python $S2/check_pmt.py $W/dump/*.npz

    # 2  matching: one job per stream S (the lines of streams_l2.txt)
    python $S2/match_what.py --dumps "$W/dump/${S}_*.npz" --out $W --parts 4 --tag $S

    # 3  nodes of the training sample
    python $S2/share_hist.py --npz "$W/npz/*_part_*.npz" --label "LI Level2" --out $W/share_hist
    python $MF/dom_clusters.py --npz "$W/npz/*_part_*.npz" --out $W/clusters
    python $S2/link_li.py --study $W
    python $MF/pf_nodes.py --npz "$W/npz_li/*_part_*.npz" --clusters $W/clusters_li --labels nuvsmu --out $W/mf_nodes_R5_li

    # 4  stage-3 events: pulses from the parquets, truth from the same events taken through steps 1-2 with the m1 lists
    $ICETRAY_SHELL python $S2/extract_what.py --list $S2/lists/$L.txt --first $F --n 1 --out $W/run1/dump/${L}_$(printf %03d $F).npz
    python $S2/match_what.py --dumps "$W/run1/dump/*.npz" --out $W/run1
    python $S2/s3_parquet_hits.py --lists $S2/lists/li_*.txt --truth "$W/run1/npz/*_part_*.npz" --out $W/s3/npz_li
    python $MF/dom_clusters.py --npz "$W/s3/npz_li/*_part_*.npz" --out $W/s3/clusters_li
    python $MF/pf_nodes.py --npz "$W/s3/npz_li/*_part_*.npz" --clusters $W/s3/clusters_li --labels nuvsmu --out $W/s3/mf_nodes_R5_li

    # 5  train on the Level2 sample, apply to the stage-3 events (--holdout 0: every event)
    python $MF/pf_maskformer.py train --nodes $W/mf_nodes_R5_li --tag scratch --holdout 5 --epochs 80 --patience 12
    mkdir -p $W/s3/mf_nodes_R5_li/l2_scratch; cp $W/mf_nodes_R5_li/run_scratch/model_best.pt $W/s3/mf_nodes_R5_li/l2_scratch/
    python $MF/pf_maskformer.py eval --run $W/s3/mf_nodes_R5_li/l2_scratch --nodes $W/s3/mf_nodes_R5_li --holdout 0

    # 6  scores: Level2 test events, then the stage-3 events
    python $MF/seg_vs_truth.py --run $W/mf_nodes_R5_li/run_scratch --npz-dir $W/npz_li --clusters $W/clusters_li
    python $MF/dom_report.py --run $W/mf_nodes_R5_li/run_scratch
    python $S2/report_nuvsmu.py --run $W/mf_nodes_R5_li/run_scratch --npz-dir $W/npz_li
    python $MF/seg_vs_truth.py --run $W/s3/mf_nodes_R5_li/l2_scratch --npz-dir $W/s3/npz_li --clusters $W/s3/clusters_li
    python $MF/dom_report.py --run $W/s3/mf_nodes_R5_li/l2_scratch
    python $S2/s3_report.py --li-run $W/s3/mf_nodes_R5_li/l2_scratch --li-npz $W/s3/npz_li --out $W/s3_report

`make_lists_l2.py` writes the Level2 lists (`lists_l2/`: "<i3 file> -"); the stage-3 lists (`lists/`) hold
"<i3 file> <m1 parquet>" per line. The lists are not in the repository.

## References

- GLOW: Kobylianskii et al., arXiv:2508.20092 (code: `hepattn`, `experiments/clic`)
- MaskFormer, arXiv:2107.06278; Mask2Former, arXiv:2112.01527; HGPflow, arXiv:2410.23236
