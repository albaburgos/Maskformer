# MaskFormer particle-flow segmentation for IceCube

Per-pulse segmentation of IceCube events into particles (neutrino / coincident muon, track / cascade) with a MaskFormer on DOM nodes,
trained on reco pulses labelled by reco <-> MC-truth matching. Code only: data, checkpoints and logs stay on FASRC.

## Layout

| directory | content |
|---|---|
| `maskformer/` | the model: `pf_nodes.py` (pulses -> node files: one DOM per node at R = 5 m, or one pulse per node at R = 0), `pf_maskformer.py` (train / eval), `seg_vs_truth.py` (per-pulse segmentation vs truth), `dom_report.py` (per-DOM true vs reco share) |
| `common/` | general code shared by the studies |
| `common/recotruth/` | reco <-> truth matching: `extract.py` (icetray: MCPE + PMTResponseSimulator + reco pulses), `match.py` (meows two-step association MCPE -> MC pulse -> reco pulse, soft per-pulse share), `plots.py`, `export_event.py` |
| `common/dom_clusters.py` | one cluster per DOM. Identical to anti-kT at R = 5 m (below the 7 m DOM spacing) without running it; not valid for larger R |
| `common/antikt.py` | the anti-kT clustering itself (any R, optional time term) |
| `common/build_balanced.py`, `common/doms_xyz.npy`, `common/icetray_env.sh` | sample balancing helper, DOM positions, icetray environment (cvmfs py3-v4.3.0, icetray v1.11.1) |
| `study1_numu180/` | study 1: numu CC reco-truth matched track / cascade segmentation, 180 NuGen files (`recotruth_numu180_R5`) |
| `study2_what/` | study 2: coincident-muon removal on the WhaT stage-3 selection (LI Level2 training, inference on stage-3 parquet pulses) |
| `other/maskformer_early/` | earlier MaskFormer studies (SIREN coincident, balanced, real data) and tools; their sbatch scripts ran from the old project root and call scripts not in this repo (`pandora/pf_cluster.py`, `data_to_npz.py`) |
| `other/what_run1/` | first WhaT chain (training on stage-3 LI only, MuonGun lists), superseded by study 2 |

Paths: the sbatch scripts take the code from `$REPO` (export `REPO=<repository root>` before `sbatch`; `run_recotruth.sh` sets it)
and read / write data under FASRC working directories (`W=...`, `STUDY=...`) that must be changed to run elsewhere.

## Study 1: numu CC reco-truth matched (recotruth_numu180_R5)

    STUDY=<out dir> FILES=study1_numu180/files_numu.txt NFILES=180 PER_BLOCK=10 R=5 LABELS=topology \
      bash study1_numu180/run_recotruth.sh all

`run_recotruth.sh` submits `recotruth_cpu.sbatch` (extract -> match -> plots -> DOM clusters -> node files) and `recotruth_gpu.sbatch`
(train from scratch -> seg_vs_truth -> training curves). 180 numu files, CC, SRTInIcePulses, R = 5 m nodes, track / cascade objects.
Result: `study1_numu180/report_recotruth_numu180_R5.md`.

## Study 2: WhaT stage-3 coincident-muon removal

1. `make_lists_l2.py` -> `lists_l2/`; `run_l2_extract.sbatch` (`extract_what.py`: LI Level2 MCPE + PMT simulation + SRTInIcePulses); `smoke_l2.sbatch` = test
2. `run_l2_match.sbatch` (`match_what.py`, reuses `common/recotruth/match.py`) -> soft neutrino / muon share per reco pulse; `check_pmt.py` = truth check
3. `run_l2_cpu.sbatch`: `share_hist.py`, DOM clusters, `link_li.py`, node files; `s3_parquet_hits.py` builds the stage-3 parquet hits (`lists/`)
4. `run_l2_gpu.sbatch`: train `pf_maskformer.py`, evaluate on the LI holdout and the stage-3 events
5. `run_l2_score.sbatch` (array: `seg_vs_truth.py`, `dom_report.py`; `REPORT=1`: `s3_report.py`, `report_nuvsmu.py`)
6. `export_s3_examples.py`: example events, confusion matrices, training curves

Results: `study2_what/s3_report.md`, `study2_what/export_s3_summary.md`.
