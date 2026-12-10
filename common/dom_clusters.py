"""Anti-kT R = 5 m labels of the 3 ns units without running antikt.py: with R = 5 m below the 7 m DOM spacing (space-only
distance, ct_scale 0) every cluster is exactly one DOM (same-DOM units have d_ij = 0 and merge first; two DOMs have
d_ij >= 1.96 x min(1/q^2) > d_iB, so they never merge), numbered per event by decreasing charge as antikt.py does.
Writes <out>/<stem>_R5.npz with the keys pf_nodes.py / seg_vs_truth.py read (labels, offsets, R, cl_*).  Verified against
antikt.py on the first 20 events of part 0000 (identical labels).

  python dom_clusters.py --npz "npz/coinc_siren_part_*.npz" --out clusters
"""
import argparse, glob, os
import numpy as np

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--npz", nargs="+", required=True); ap.add_argument("--out", default="clusters"); ap.add_argument("--R", type=float, default=5.0)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
for p in sorted(set(sum([glob.glob(x) for x in a.npz], []))):
    d = np.load(p, allow_pickle=False); stem = os.path.basename(p)[:-4]
    hits, dom, off = d["hits"], d["hit_dom"].astype(np.int64), d["offsets"]; N = len(off) - 1
    labels = np.zeros(len(dom), np.int16); cl_ev, cl_id, cl_q, cl_n, cl_pos, cl_t = [], [], [], [], [], []
    for e in range(N):
        s, f = off[e], off[e + 1]; q = hits[s:f, 4].astype(np.float64); t = hits[s:f, 3].astype(np.float64)
        ud, inv = np.unique(dom[s:f], return_inverse=True); Q = np.bincount(inv, q)
        order = np.argsort(-Q, kind="stable"); rank = np.empty(len(ud), np.int64); rank[order] = np.arange(len(ud))
        labels[s:f] = rank[inv]
        for k in order:
            m = inv == k
            cl_ev.append(e); cl_id.append(rank[k]); cl_q.append(Q[k]); cl_n.append(int(m.sum())); cl_pos.append(hits[s:f][m][0, :3]); cl_t.append(np.sum(q[m] * t[m]) / Q[k])
    np.savez_compressed(os.path.join(a.out, f"{stem}_R{int(a.R)}.npz"), labels=labels, offsets=off, R=a.R, ct_scale=0.0,
                        cl_event=np.asarray(cl_ev, np.int32), cl_id=np.asarray(cl_id, np.int16), cl_charge=np.asarray(cl_q),
                        cl_n=np.asarray(cl_n, np.int32), cl_pos=np.asarray(cl_pos).reshape(-1, 3), cl_t=np.asarray(cl_t))
    print(f"{stem}: {N} events, {len(cl_q)} DOM clusters (mean {len(cl_q) / N:.1f} per event, max {np.bincount(cl_ev).max()})", flush=True)
