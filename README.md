# AntiKT: particle flow for coincident muons in IceCube

An atmospheric muon that crosses IceCube at the same time as a neutrino interaction leaves its light in the
same event. This repository tests whether the two can be separated pulse by pulse with a particle-flow
approach taken from collider physics:

1. convert simulated events into sparse hit files, with the true source of every pulse where the simulation
   provides it (neutrino interaction, coincident muon or noise);
2. cluster the pulses of an event with anti-kT (Cacciari, Salam, Soyez, JHEP 04 (2008) 063), with the charge
   of a pulse in the role of transverse momentum and the distance between DOMs in metres in the role of the
   angular distance;
3. turn every cluster into one input node of a MaskFormer built after
   [GLOW](https://arxiv.org/abs/2508.20092): a transformer with learned particle queries that returns a set
   of particles, each with a class, its share of every cluster's charge, an energy and a direction. The
   number of particles is not fixed: a query can also answer "no particle";
4. score the result against the truth: how many particles were found per event, and how much of the light
   was given to the right one.

## Layout

| step | files |
|---|---|
| hit files | `siren_to_npz.py` (needs icetray): Level 2 pulses of a ν_μ CC sample generated with [SIREN](https://github.com/Harvard-Neutrino/SIREN) and a through-going muon on the same line, every pulse labelled by the simulated photons on its DOM. `root_to_npz.py`: oscNext ν_e CC events with an overlaid MuonGun muon, and ν_μ CC events. `pandora/he_to_npz.py`: oscNext events in a range of visible energy, one file set per interaction class. |
| clustering | `pandora/pf_cluster.py`: anti-kT on the pulses of every event, for one or several radii `--R` (metres) |
| nodes | `maskformer/pf_nodes.py`: one node per cluster (20 features of geometry, time and charge; no truth, nothing fitted) and the truth particles as targets. `--labels topology`, `flavour`, `oscnext`, `source` or `source3` sets what the class of a particle means; `source` is neutrino or muon, `source3` splits the neutrino into its muon and its hadronic cascade. Where the hit file gives the share of every pulse's light per source, the targets are those shares instead of one source per pulse. `--R 0` skips the clustering: every pulse is a node. |
| model | `maskformer/pf_maskformer.py train` and `eval`: self-attention encoder, learned particle queries, masked-attention decoder, and heads for class, mask, incidence (charge shares), energy and direction; Hungarian matching of queries to truth particles; `--init` starts from the weights of another run |
| balanced sample | `maskformer/build_balanced.py`: the coincident events plus the same number of neutrino-only ν_μ CC events drawn to the same visible-energy spectrum, so that the number of particles in an event is not known in advance |
| scoring | `maskformer/seg_vs_truth.py`: true light shares of every pulse against the predicted ones, by pulse count and by charge, for two or three sources; purity and efficiency per event; and the limit set by the clusters themselves (every cluster given whole to its majority source). It writes the true and the predicted shares of every test pulse to `seg_pulses.npz`. `maskformer/dom_report.py` reads that file and compares the shares per DOM. |
| event display | `maskformer/export_display_events.py` writes a few test events with the true and the predicted label of every pulse; `coinc_siren/display_event.py` draws them: truth, truth against prediction, or an animation in time |

Each script documents its options, inputs and outputs in its docstring.

## Running

The scripts are run from one working directory that holds the hit files; the default paths in their options
follow the author's directory layout and can all be set on the command line. For the coincident sample
(`npz_siren/`, written by `siren_to_npz.py`):

```
python pandora/pf_cluster.py --npz npz_siren/coinc_siren_part_*.npz --out clusters_siren --R 5 20
python maskformer/pf_nodes.py --npz "npz_siren/coinc_siren_part_*.npz" --clusters clusters_siren --R 5 --labels source --out mf_nodes_R5_siren
python maskformer/pf_maskformer.py train --nodes mf_nodes_R5_siren --holdout 5 --tag scratch --epochs 80 --patience 12 --write-nodes
python maskformer/seg_vs_truth.py --run mf_nodes_R5_siren/run_scratch --nodes mf_nodes_R5_siren --npz-dir npz_siren --clusters clusters_siren --R 5
```

`--holdout 5` keeps every fifth event for the test and the next one for validation. To fine-tune a model
trained on another sample instead of starting from random weights, add `--init <run>/model_best.pt --lr 5e-5`.

For the balanced sample, `build_balanced.py` writes the neutrino-only parts into `npz_balanced/` and links the
coincident parts and their clusters in, so only the new parts are clustered:

```
python maskformer/build_balanced.py
python pandora/pf_cluster.py --npz npz_balanced/numu_cc_part_*.npz --out clusters_balanced --R 5
python maskformer/pf_nodes.py --npz "npz_balanced/*_part_*.npz" --clusters clusters_balanced --R 5 --labels source --out mf_nodes_R5_bal
python maskformer/pf_maskformer.py train --nodes mf_nodes_R5_bal --holdout 5 --tag scratch --epochs 100 --patience 12 --write-nodes
python maskformer/seg_vs_truth.py --run mf_nodes_R5_bal/run_scratch --nodes mf_nodes_R5_bal --npz-dir npz_balanced --clusters clusters_balanced --R 5
```

## Requirements

* Python 3 with numpy, scipy, pandas and matplotlib.
* PyTorch for `pf_maskformer.py`; training is meant for a GPU.
* uproot for `root_to_npz.py` and `pandora/he_to_npz.py`.
* icetray (IceCube software) for `siren_to_npz.py`.
* pillow or ffmpeg for the animated event displays.

## Not included

* Hit files, clusters, node files, checkpoints, result tables and figures (see `.gitignore`).
* The event generation that produces the files `siren_to_npz.py` reads: SIREN, muon propagation, photon
  propagation, detector simulation and the Level 1 and Level 2 processing.
* The newer hit extraction that writes the light shares per source for every pulse (`hit_frac`) and the
  energies and directions of the muon and the hadronic cascade. `--labels source3` needs those files; with
  the files of the `siren_to_npz.py` in this snapshot (`hit_frac_mu`) the scripts work with two sources.
* The Slurm launchers.
* The earlier chain that this model replaces, with track and cascade hypothesis fits in the style of the
  Pandora particle-flow algorithm. Some docstrings refer to its scripts (`antikt.py`, `pandora/pf_fit.py`,
  `pandora/pf_topology.py`, `pandora/pf_salt4.py`); they are not in this snapshot.

## References

* Anti-kT: M. Cacciari, G. P. Salam, G. Soyez, JHEP 04 (2008) 063.
* MaskFormer: B. Cheng, A. Schwing, A. Kirillov, [arXiv:2107.06278](https://arxiv.org/abs/2107.06278).
* Mask2Former (masked attention): B. Cheng et al., [arXiv:2112.01527](https://arxiv.org/abs/2112.01527).
* HGPflow (incidence matrix): N. Kakati et al., [arXiv:2410.23236](https://arxiv.org/abs/2410.23236).
* GLOW: D. Kobylianskii et al., [arXiv:2508.20092](https://arxiv.org/abs/2508.20092).
