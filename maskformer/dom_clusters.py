"""One cluster per DOM: the node label of every pulse for pf_nodes.py --R 5.

  python dom_clusters.py --npz "<study>/npz/*_part_*.npz" --out <study>/clusters

The label of a pulse is the rank of its DOM in charge within the event (0 = the DOM with most charge).  This is what anti-kT clustering
with R = 5 m and a space-only distance gives, without running it: R is below the 7 m DOM spacing, so the pulses of a DOM merge
(distance 0) and two DOMs never do.  It does not hold for a larger R.
Output <out>/<stem>_R5.npz: labels [P] (in the order of the hits), offsets, R.
"""
import argparse, glob, os
import numpy as np

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--npz", nargs="+", required=True); ap.add_argument("--out", default="clusters"); ap.add_argument("--R", type=float, default=5.0)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
for p in sorted(set(sum([glob.glob(x) for x in a.npz], []))):
    d = np.load(p, allow_pickle=False); stem = os.path.basename(p)[:-4]
    q, dom, off = d["hits"][:, 4].astype(np.float64), d["hit_dom"].astype(np.int64), d["offsets"]; N = len(off) - 1
    labels = np.zeros(len(dom), np.int16); n_dom = np.zeros(N, np.int64)
    for e in range(N):
        s, f = off[e], off[e + 1]
        ud, inv = np.unique(dom[s:f], return_inverse=True); Q = np.bincount(inv, q[s:f])
        order = np.argsort(-Q, kind="stable"); rank = np.empty(len(ud), np.int64); rank[order] = np.arange(len(ud))
        labels[s:f] = rank[inv]; n_dom[e] = len(ud)
    np.savez_compressed(os.path.join(a.out, f"{stem}_R{int(a.R)}.npz"), labels=labels, offsets=off, R=a.R)
    print(f"{stem}: {N} events, {n_dom.sum()} DOM clusters (mean {n_dom.sum() / N:.1f} per event, max {n_dom.max()})", flush=True)
