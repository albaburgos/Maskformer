"""Hits files -> node files for pf_maskformer.py: the input nodes with their features and the truth objects as targets (numpy only).

  python pf_nodes.py --npz "<study>/npz/*_part_*.npz" --clusters <study>/clusters --R 5 --labels topology --out <study>/mf_nodes_R5
  python pf_nodes.py --npz "<study>/npz/*_part_*.npz" --R 0 --labels topology --out <study>/mf_nodes_R0

Nodes
  --R 5   one node per DOM: the labels of dom_clusters.py (<clusters>/<stem>_R5.npz)
  --R 0   one node per pulse
  Nodes are numbered by decreasing charge within the event; an event with more than --max-nodes nodes keeps the first ones.

Node features (F_NAMES; all of order 1, none from truth)
  centroid / 500 m, centroid relative to the charge centre of the event / 200 m, log1p of charge, pulses and DOMs,
  first and charge-weighted mean time relative to the charge-median time of the event / 1000 ns, duration / 1000 ns,
  spatial extent / 50 m, linearity, principal axis along increasing time (0 for a single DOM), apparent speed along it / 0.3 m/ns,
  largest pulse / node charge, node charge / event charge

Truth objects (the targets) come from hit_frac [P, 3] of the hits file: the share of every pulse's light made by the charged
lepton (column 0), by the hadrons (1) and by other particles, i.e. a coincident muon (2).  NaN rows are pulses without MC light;
they belong to no object.  The objects and their classes depend on --labels and on the sample of the file (TRUTH):
  topology   reco-truth files (recotruth/match.py)    lepton -> track for numu CC, cascade otherwise; hadrons -> cascade
  lephad     the same files                           lepton | hadrons
  nuvsmu     WhaT files (study2_what/match_what.py)   neutrino = lepton + hadrons | muon = other
An object is a target if it made most of the light of at least --min-pulses pulses and has a finite energy.

Incidence   inc[i, p] = charge of node i made by object p / charge of node i   (a pulse gives every object its share)

Output  <out>/nodes_<stem>.npz
  per node    feat [M, F], pos [M, 3] (centroid, m), t [M] (charge-weighted mean time, ns from the first pulse), q [M] (PE),
              inc [M, P_MAX]
  per event   offsets [N + 1], p_class [N, P_MAX] (index into classes, -1 = empty slot), p_logE (log10 GeV), p_dir [N, P_MAX, 3],
              p_q (true charge), p_npulse, event, E_vis_gev, n_hits, qtot, n_dropped (nodes beyond --max-nodes)
  R, labels, min_pulses, sample, feature_names, classes
"""
import argparse, glob, os, time
import numpy as np

P_MAX = 3                                          # truth slots per event in the node files (the label sets below fill at most two)
N_DOM = 5160
LABELS = {"topology": ["cascade", "track"], "lephad": ["lepton", "hadrons"], "nuvsmu": ["neutrino", "muon"]}
# a truth object = (class, hit_frac columns it owns, energy key, direction key); one slot per object, in this order
LEPTON, HADRONS = ((0,), "E_lep_gev", "lep_dir"), ((1,), "E_had_gev", "had_dir")
NEUTRINO, MUON = ((0, 1), "E_nu_gev", "nu_dir"), ((2,), "E_oth_gev", "oth_dir")
TRUTH = {
    "topology": {"numu_lh": [("track", *LEPTON), ("cascade", *HADRONS)], "nue_lh": [("cascade", *LEPTON), ("cascade", *HADRONS)],
                 "nutau_lh": [("cascade", *LEPTON), ("cascade", *HADRONS)], "nc_lh": [("cascade", *HADRONS)]},
    "lephad": {"numu_lh": [("lepton", *LEPTON), ("hadrons", *HADRONS)], "nue_lh": [("lepton", *LEPTON), ("hadrons", *HADRONS)],
               "nutau_lh": [("lepton", *LEPTON), ("hadrons", *HADRONS)], "nc_lh": [("hadrons", *HADRONS)]},
    "nuvsmu": {s: [("neutrino", *NEUTRINO), ("muon", *MUON)] for s in ("veto_start", "veto_enter", "veto_casc", "li_bal")},
}
F_NAMES = ["x", "y", "z", "dx", "dy", "dz", "log1p_q", "log1p_npulse", "log1p_ndom", "t_first", "t_mean", "duration",
           "extent", "linearity", "ax", "ay", "az", "speed", "qmax_frac", "q_frac"]


def pulse_labels(d):
    """R = 0: the node of every pulse = its rank in charge within the event (0 = the largest pulse)"""
    off = d["offsets"]; N = len(off) - 1; P = int(off[N]); q = d["hits"][:P, 4]
    ev = np.repeat(np.arange(N), np.diff(off)); lab = np.empty(P, np.int64)
    order = np.lexsort((-q, ev)); lab[order] = np.arange(P) - np.repeat(off[:N], np.diff(off))
    return lab


def build_nodes(d, labels, scheme="topology", min_pulses=1, max_nodes=512):
    """nodes and targets of one hits file d for the node label of every pulse"""
    classes = LABELS[scheme]
    off = d["offsets"]; N = len(off) - 1; P = int(off[N])
    assert N > 0 and np.diff(off).min() > 0, "an event without pulses"
    assert len(labels) == P, "the node labels do not belong to this hits file"
    hits = d["hits"].astype(np.float64); x, t, q = hits[:, :3], hits[:, 3], hits[:, 4]
    dom, lab = d["hit_dom"].astype(np.int64), labels.astype(np.int64)
    ev = np.repeat(np.arange(N), np.diff(off))
    ncl = np.maximum.reduceat(lab, off[:-1]) + 1                     # nodes per event
    coff = np.concatenate([[0], np.cumsum(ncl)]); g = coff[ev] + lab; M = int(coff[-1])   # g = node of every pulse
    # ---- event reference: charge centre and charge-median time (the pulses of an event are sorted by time)
    Q = np.bincount(ev, q, N)
    centre = np.stack([np.bincount(ev, q * x[:, k], N) for k in range(3)], 1) / Q[:, None]
    cum = np.cumsum(q); before = np.concatenate([[0.0], cum])[off[:-1]]
    t_med = t[np.minimum(np.searchsorted(cum, before + 0.5 * Q), off[1:] - 1)]
    # ---- per node: charge, centroid, times
    qn = np.bincount(g, q, M); nn = np.bincount(g, minlength=M)
    c = np.stack([np.bincount(g, q * x[:, k], M) for k in range(3)], 1) / qn[:, None]
    tm = np.bincount(g, q * t, M) / qn
    tmin = np.full(M, np.inf); np.minimum.at(tmin, g, t); tmax = np.full(M, -np.inf); np.maximum.at(tmax, g, t)
    qmax = np.zeros(M); np.maximum.at(qmax, g, q)
    ndom = np.bincount(np.unique(g * N_DOM + dom) // N_DOM, minlength=M)
    # ---- shape: principal axis of the charge distribution, oriented along increasing time, apparent speed along it
    dx = x - c[g]
    cov = np.zeros((M, 3, 3))
    for a in range(3):
        for b in range(a, 3):
            cov[:, a, b] = cov[:, b, a] = np.bincount(g, q * dx[:, a] * dx[:, b], M) / qn
    lam, vec = np.linalg.eigh(cov); lam = np.clip(lam[:, ::-1], 0, None); axis = vec[:, :, -1]
    tot = lam.sum(1); flat = tot < 1e-6                              # a single DOM: no axis
    lin = np.where(flat, 1.0, lam[:, 0] / np.where(flat, 1.0, tot))
    s = np.sum(dx * axis[g], 1); dt = t - tm[g]
    num = np.bincount(g, q * dt * s, M); den = np.bincount(g, q * dt * dt, M)
    axis = axis * np.where(num < 0, -1.0, 1.0)[:, None]; axis[flat] = 0.0
    speed = np.where(den > 0, np.abs(num) / np.where(den > 0, den, 1.0), 0.0); speed[flat] = 0.0
    node_ev = np.repeat(np.arange(N), ncl)
    feat = np.column_stack([c / 500.0, (c - centre[node_ev]) / 200.0, np.log1p(qn), np.log1p(nn), np.log1p(ndom),
                            (tmin - t_med[node_ev]) / 1000.0, (tm - t_med[node_ev]) / 1000.0, (tmax - tmin) / 1000.0,
                            np.sqrt(tot) / 50.0, lin, axis, np.clip(speed, 0, 1.0) / 0.3, qmax / qn, qn / Q[node_ev]])
    assert feat.shape[1] == len(F_NAMES)
    # ---- truth objects and the incidence matrix
    sample = str(d["sample"])
    if sample not in TRUTH[scheme]:
        raise SystemExit(f"sample {sample!r} has no truth objects for --labels {scheme} (TRUTH)")
    frac = np.nan_to_num(d["hit_frac"].astype(np.float64))           # pulses without MC light: no share for anybody
    p_class = np.full((N, P_MAX), -1, np.int8); p_logE = np.full((N, P_MAX), np.nan); p_dir = np.full((N, P_MAX, 3), np.nan)
    p_q = np.zeros((N, P_MAX)); p_np = np.zeros((N, P_MAX), np.int32); inc = np.zeros((M, P_MAX), np.float32)
    for slot, (name, cols, ekey, dkey) in enumerate(TRUTH[scheme][sample]):
        w = frac[:, list(cols)].sum(1)                               # share of every pulse that is this object's
        npul = np.bincount(ev[w > 0.5], minlength=N); ok = npul >= min_pulses
        E = d[ekey].astype(np.float64); ok &= np.isfinite(E) & (E > 0)
        u = d[dkey].astype(np.float64); u = u / np.linalg.norm(u, axis=1, keepdims=True)
        p_class[ok, slot] = classes.index(name); p_logE[ok, slot] = np.log10(E[ok]); p_dir[ok, slot] = u[ok]
        p_q[:, slot] = np.bincount(ev, q * w, N); p_np[:, slot] = npul
        inc[:, slot] = np.where(ok[node_ev], np.bincount(g, q * w, M) / qn, 0.0)
    # ---- events with too many nodes keep the first ones (the node number is the rank in charge)
    keep = np.arange(M) - coff[node_ev] < max_nodes
    return dict(feat=feat[keep].astype(np.float32), pos=c[keep].astype(np.float32), t=tm[keep].astype(np.float32),
                q=qn[keep].astype(np.float32), inc=inc[keep], offsets=np.concatenate([[0], np.cumsum(np.minimum(ncl, max_nodes))]),
                p_class=p_class, p_logE=p_logE.astype(np.float32), p_dir=p_dir.astype(np.float32), p_q=p_q.astype(np.float32),
                p_npulse=p_np, event=np.arange(N, dtype=np.int32), E_vis_gev=d["E_vis_gev"].astype(np.float32),
                n_hits=np.diff(off).astype(np.int32), qtot=Q.astype(np.float32), n_dropped=(ncl - np.minimum(ncl, max_nodes)).astype(np.int32),
                sample=sample, feature_names=np.array(F_NAMES), classes=np.array(classes))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--npz", required=True, nargs="+", help="hits files (globs allowed)")
    ap.add_argument("--clusters", help="output directory of dom_clusters.py (not needed with --R 0)")
    ap.add_argument("--R", type=int, default=5, help="5 = one node per DOM, 0 = one node per pulse")
    ap.add_argument("--labels", choices=sorted(LABELS), default="topology", help="classes of the truth objects")
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-pulses", type=int, default=1, help="a truth object needs this many pulses to be a target")
    ap.add_argument("--max-nodes", type=int, default=512)
    ap.add_argument("--overwrite", action="store_true", help="redo the files whose output exists")
    a = ap.parse_args()
    if a.R and not a.clusters:
        raise SystemExit("--clusters is needed unless --R 0")
    os.makedirs(a.out, exist_ok=True); classes = LABELS[a.labels]
    paths = sorted(set(sum([glob.glob(p) for p in a.npz], [])))
    if not paths:
        raise SystemExit(f"no hits file matches {a.npz}")
    for p in paths:
        stem = os.path.basename(p)[:-4]; dst = os.path.join(a.out, f"nodes_{stem}.npz")
        if os.path.exists(dst) and not a.overwrite:
            print(f"{stem}: exists, skipped (--overwrite to redo)", flush=True); continue
        t0 = time.time()
        d = np.load(p, allow_pickle=False)
        labels = pulse_labels(d) if a.R == 0 else np.load(os.path.join(a.clusters, f"{stem}_R{a.R}.npz"))["labels"]
        z = build_nodes(d, labels, a.labels, a.min_pulses, a.max_nodes)
        np.savez_compressed(dst, R=a.R, min_pulses=a.min_pulses, labels=a.labels, **z)
        n = np.diff(z["offsets"]); ok = z["p_class"] >= 0
        mixed = np.mean((z["inc"].max(1) < 0.9) & (z["inc"].sum(1) > 0))
        print(f"{stem}: {len(n)} events, {n.sum()} nodes (mean {n.mean():.1f}, max {n.max()}), particles "
              + ", ".join(f"{classes[k]} {int(np.sum(z['p_class'][ok] == k))}" for k in range(len(classes)) if np.any(z["p_class"][ok] == k))
              + f", mixed nodes {100 * mixed:.1f} %, truncated events {int(np.sum(z['n_dropped'] > 0))}, {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
