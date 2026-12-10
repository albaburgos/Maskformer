"""File lists of the L2 plan (2026-12-09, Alba: "L2 i3 -> neutrino / other matching, pretrain MaskFormer on L2, apply at stage 3 to the
coincident muons"; MuonGun part dropped 2026-12-10).
  lists_l2/li_<ds>_<CC|NC>.txt  LI Level2 files with file number % 5 == 1, N_PER per set and interaction, lines "<L2 path> -"
                                ("-" = no m1 list -> extract_what.py keeps EVERY InIceSplit split with >= 8 SRT DOMs = the L2 sample).
                                % 5 == 1: disjoint from the % 5 == 0 files whose stage-3 events are the run1 LI test set (npz_li_test).
  python make_lists_l2.py [--n-per 6]"""
import argparse, glob, os, re

M = "/n/holylfs05/LABS/arguelles_delgado_lab/Lab/IceCube_MC"
M1 = "/n/holylfs05/LABS/arguelles_delgado_lab/Everyone/awen/analysis/y-tau/WhaT/processed_outputs/v7/m1"
LI = {"22698": "NuMu", "22703": "NuMu", "22704": "NuMu", "22705": "NuE", "22707": "NuE", "22708": "NuE", "22710": "NuTau", "22712": "NuTau", "22715": "NuTau"}
ap = argparse.ArgumentParser(description=__doc__); ap.add_argument("--n-per", type=int, default=6); ap.add_argument("--mod", type=int, default=1)
a = ap.parse_args(); here = os.path.dirname(os.path.abspath(__file__)); out = f"{here}/lists_l2"; os.makedirs(out, exist_ok=True)


def num(p): return int(re.search(r"\.(\d+)\.i3\.zst$", p).group(1))


for ds, flav in LI.items():
    for it in ("CC", "NC"):
        fs = sorted(glob.glob(f"{M}/{ds}/*/Level2_{flav}_{it}.0{ds}.*.i3.zst"), key=num)
        pick = [p for p in fs if num(p) % 5 == a.mod][:a.n_per]
        open(f"{out}/li_{ds}_{it}.txt", "w").write("".join(f"{p} -\n" for p in pick)); print(f"li_{ds}_{it}: {len(pick)} of {len(fs)} files")

