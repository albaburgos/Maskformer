"""File lists of the LeptonInjector Level2 training sample: lists_l2/li_<set>_<CC|NC>.txt with lines "<Level2 i3 file> -".

  python make_lists_l2.py [--n-per 6] [--mod 1]

Per set and interaction, the first --n-per files with file number % 5 == --mod.  "-" stands for "no m1 list": extract_what.py then
keeps every InIceSplit split with at least 8 SRT DOMs.  The files with number % 5 == 0 are left out: the stage-3 test events
(lists/) come from them.
"""
import argparse, glob, os, re

M = "/n/holylfs05/LABS/arguelles_delgado_lab/Lab/IceCube_MC"
LI = {"22698": "NuMu", "22703": "NuMu", "22704": "NuMu", "22705": "NuE", "22707": "NuE", "22708": "NuE", "22710": "NuTau", "22712": "NuTau", "22715": "NuTau"}
ap = argparse.ArgumentParser(description=__doc__); ap.add_argument("--n-per", type=int, default=6); ap.add_argument("--mod", type=int, default=1)
a = ap.parse_args(); here = os.path.dirname(os.path.abspath(__file__)); out = f"{here}/lists_l2"; os.makedirs(out, exist_ok=True)


def num(p): return int(re.search(r"\.(\d+)\.i3\.zst$", p).group(1))


for ds, flav in LI.items():
    for it in ("CC", "NC"):
        fs = sorted(glob.glob(f"{M}/{ds}/*/Level2_{flav}_{it}.0{ds}.*.i3.zst"), key=num)
        pick = [p for p in fs if num(p) % 5 == a.mod][:a.n_per]
        open(f"{out}/li_{ds}_{it}.txt", "w").write("".join(f"{p} -\n" for p in pick)); print(f"li_{ds}_{it}: {len(pick)} of {len(fs)} files")

