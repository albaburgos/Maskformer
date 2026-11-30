"""Step 1 of 3 -- anti-kT clustering of the pulses of every event.

  python pandora/pf_cluster.py --npz npz_hits/coinc_part_0000.npz [...] --out clusters --R 5 20 50 [--ct-scale 0] [--limit N]

Every pulse is a "particle" with transverse momentum = its charge q (PE) and angular separation = the distance in m
between DOMs (optionally extended by ct_scale * c * dt):

    d_ij = min(1/q_i^2, 1/q_j^2) |x_i - x_j|^2 / R^2        d_iB = 1/q_i^2

The smallest d is taken at each step: d_ij merges i and j (charge sum, charge-weighted position and time), d_iB closes i
as a cluster.  Clusters are numbered per event by decreasing charge (0 = hardest).  The step-2 fit uses the R = 50 m
labels for the cascade seed; step 3 uses the labels of every R it is asked for to group pulses into objects.

Outputs (identical format to antikt.py, so existing clusters/ files can be reused):
  <out>/<stem>_R<R>.npz            labels int16 [P] (same order as the input npz), offsets, cl_event, cl_id, cl_charge,
                                   cl_n, cl_pos [.,3], cl_t
  <out>/<stem>_R<R>_clusters.csv   one row per cluster: geometry + truth composition (cluster_features)
  <out>/<stem>_antikt.json         parameters and timings
No truth is used except in the composition columns of the csv.
"""
import argparse, json, os, time
import numpy as np, pandas as pd

C = 0.299792458                       # m / ns
HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)


def antikt_event(xyz, t, q, R, ct_scale=0.0):
    """labels [n] (cluster per pulse, by decreasing cluster charge) and per-cluster charge, position [3], time"""
    n = len(q)
    if n == 0:
        return np.zeros(0, np.int16), np.zeros(0), np.zeros((0, 3)), np.zeros(0)
    P = np.asarray(xyz, np.float64)
    if ct_scale:
        P = np.hstack([P, (ct_scale * C * np.asarray(t, np.float64))[:, None]])
    P = P.copy(); Q = np.asarray(q, np.float64).copy(); T = np.asarray(t, np.float64).copy()
    diff = P[:, None, :] - P[None, :, :]
    D2 = np.einsum("ijk,ijk->ij", diff, diff)
    R2 = float(R) ** 2
    alive = np.ones(n, bool); members = [[i] for i in range(n)]; clusters = []
    while alive.any():
        a = np.flatnonzero(alive)
        inv = 1.0 / np.square(Q[a])
        if len(a) == 1:
            i = a[0]; clusters.append((Q[i], P[i, :3].copy(), T[i], members[i])); alive[i] = False; break
        dij = np.minimum.outer(inv, inv) * D2[np.ix_(a, a)] / R2
        np.fill_diagonal(dij, np.inf)
        k = int(np.argmin(dij)); ii, jj = divmod(k, len(a))
        ib = int(np.argmin(inv))
        if inv[ib] <= dij[ii, jj]:                         # beam distance smallest: close the cluster
            i = a[ib]; clusters.append((Q[i], P[i, :3].copy(), T[i], members[i])); alive[i] = False
        else:                                              # merge j into i
            i, j = a[ii], a[jj]; qs = Q[i] + Q[j]
            P[i] = (Q[i] * P[i] + Q[j] * P[j]) / qs; T[i] = (Q[i] * T[i] + Q[j] * T[j]) / qs; Q[i] = qs
            members[i] = members[i] + members[j]; members[j] = []; alive[j] = False
            d = P[i] - P
            D2[i, :] = D2[:, i] = np.einsum("ij,ij->i", d, d)
    order = np.argsort([-c[0] for c in clusters], kind="stable")
    labels = np.empty(n, np.int16); cq, cp, ct = [], [], []
    for new, old in enumerate(order):
        c = clusters[old]; labels[c[3]] = new; cq.append(c[0]); cp.append(c[1]); ct.append(c[2])
    return labels, np.asarray(cq), np.asarray(cp), np.asarray(ct)


def cluster_features(xyz, t, q, parent, dom):
    """geometry + truth composition of a group of pulses (used for clusters and for the step-3 objects)"""
    w = q / q.sum(); c = w @ xyz; d = xyz - c
    ev, vec = np.linalg.eigh((w[:, None] * d).T @ d)
    ev = np.clip(ev[::-1], 0, None); axis = vec[:, -1]
    s = d @ axis; ssum = ev.sum()
    f = dict(n_hits=len(q), n_doms=len(np.unique(dom)), charge=float(q.sum()), q_max=float(q.max()),
             cx=c[0], cy=c[1], cz=c[2], ax=axis[0], ay=axis[1], az=axis[2],
             lam1=ev[0], lam2=ev[1], lam3=ev[2], linearity=float(ev[0] / ssum) if ssum > 0 else 1.0,
             rms_perp=float(np.sqrt(max(ev[1] + ev[2], 0))), length_m=float(s.max() - s.min()),
             t_min=float(t.min()), t_max=float(t.max()), duration_ns=float(t.max() - t.min()))
    f["speed_m_ns"] = np.nan                               # slope of s against t (charge weighted); ~0.3 for a track
    if len(q) >= 3 and np.ptp(t) > 0:
        tm, sm = w @ t, w @ s; var = w @ (t - tm) ** 2
        if var > 0:
            f["speed_m_ns"] = float((w @ ((t - tm) * (s - sm))) / var)
    mu = parent == 1
    f.update(n_mu=int(mu.sum()), n_nu=int((~mu).sum()), q_mu=float(q[mu].sum()), q_nu=float(q[~mu].sum()))
    f["mu_frac"] = f["q_mu"] / f["charge"]
    return f


def run_part(npz_path, out, Rs, ct_scale=0.0, limit=0):
    d = np.load(npz_path, allow_pickle=False)
    stem = os.path.basename(npz_path)[:-4]
    hits, dom, par, off = d["hits"], d["hit_dom"], d["hit_parent"], d["offsets"]
    N = len(off) - 1 if not limit else min(limit, len(off) - 1)
    info = dict(npz=os.path.abspath(npz_path), n_events=N, n_hits=int(off[N]), R_m=list(map(float, Rs)), ct_scale=ct_scale,
                distance="euclidean DOM distance in m" + (f" + {ct_scale}*c*dt" if ct_scale else ""),
                pt="pulse charge (PE)", recombination="charge-weighted position and time (E-scheme)", timing_s={})
    for R in Rs:
        t0 = time.time()
        labels = np.zeros(int(off[N]), np.int16)
        rows, cl = [], {k: [] for k in ("ev", "id", "q", "n", "pos", "t")}
        for e in range(N):
            s, f = off[e], off[e + 1]; h = hits[s:f]
            lab, cq, cp, ct = antikt_event(h[:, :3], h[:, 3], h[:, 4], R, ct_scale)
            labels[s:f] = lab
            for k in range(len(cq)):
                m = lab == k
                feat = cluster_features(h[m, :3].astype(np.float64), h[m, 3].astype(np.float64), h[m, 4].astype(np.float64),
                                        par[s:f][m], dom[s:f][m])
                feat.update(event=e, cluster=k, R=R, truth_class=int(d["truth_class"][e])); rows.append(feat)
                for key, v in zip(cl, (e, k, cq[k], int(m.sum()), cp[k], ct[k])):
                    cl[key].append(v)
        dt = time.time() - t0; info["timing_s"][str(R)] = round(dt, 1)
        np.savez_compressed(os.path.join(out, f"{stem}_R{int(R)}.npz"), labels=labels, offsets=off[:N + 1], R=R, ct_scale=ct_scale,
                            cl_event=np.asarray(cl["ev"], np.int32), cl_id=np.asarray(cl["id"], np.int16),
                            cl_charge=np.asarray(cl["q"]), cl_n=np.asarray(cl["n"], np.int32),
                            cl_pos=np.asarray(cl["pos"]).reshape(-1, 3), cl_t=np.asarray(cl["t"]))
        df = pd.DataFrame(rows); lead = ["event", "cluster", "R", "truth_class"]
        df = df[lead + [c for c in df.columns if c not in lead]]
        df.to_csv(os.path.join(out, f"{stem}_R{int(R)}_clusters.csv"), index=False, float_format="%.4f")
        ncl = df.groupby("event").size()
        print(f"{stem} R={R:g}: {N} events, {len(df)} clusters (mean {ncl.mean():.2f}/event, "
              f"1-cluster events {np.mean(ncl == 1)*100:.1f}%), {dt:.0f}s", flush=True)
    json.dump(info, open(os.path.join(out, f"{stem}_antikt.json"), "w"), indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--npz", required=True, nargs="+")
    ap.add_argument("--out", default=os.path.join(BASE, "clusters"))
    ap.add_argument("--R", type=float, nargs="+", default=[5, 20, 50])
    ap.add_argument("--ct-scale", type=float, default=0.0)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for p in a.npz:
        run_part(p, a.out, a.R, a.ct_scale, a.limit)


if __name__ == "__main__":
    main()
