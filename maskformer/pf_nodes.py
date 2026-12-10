"""Step 2 of the MaskFormer chain -- anti-kT clusters as input nodes, truth particles as targets (numpy only).

  python maskformer/pf_nodes.py --npz "npz_hits/*_part_*.npz" --clusters clusters --R 20 --out mf_nodes_R20 [--limit N]
  python maskformer/pf_nodes.py --npz "allE_npz/he_*_part_*.npz" --clusters allE_npz/clusters --R 50 --labels flavour \
                                --out allE_npz/mf_nodes_R50_flavour

Replaces the Pandora-style step 2 (pandora/pf_fit.py: track / cascade hypothesis fits + time-residual association).
Nothing is fitted here: every anti-kT cluster of step 1 (pandora/pf_cluster.py or antikt.py, <clusters>/<stem>_R<R>.npz)
becomes one node with geometry / time / charge features, and the truth particles of the event become the targets of the
particle-flow transformer of step 3 (pf_maskformer.py; GLOW, arXiv:2508.20092).  A node plays the role of a GLOW
topocluster, the charge (PE) the role of its energy.

Truth particles (targets; they never enter the node features), by the `sample` of the hits file.  The class of a particle
depends on --labels: "topology" (default: cascade | track), "flavour" (nue_cc | numu_cc | nutau_cc | nc | muon, the
interaction of the neutrino, for the four-class question of pandora/pf_salt4.py and pf_topo4.py) or "oscnext" (the same
four event classes named by what is seen: track = numu_cc, cascade_nc, cascade_cc_e, cascade_cc_tau; muon -> track):
    sample                 particle                                        topology   flavour
    coinc                  nu_e CC: pulses with hit_parent 0,              cascade    nue_cc
                           E = E_vis_gev, direction nu_dir
                           + coincident muon: hit_parent 1,                track      muon
                           E = E_mu_gev, direction mu_dir
    numucc, numu_cc        the whole event (E_vis_gev, nu_dir)             track      numu_cc
    nue_cc                 the whole event                                 cascade    nue_cc
    nutau_cc               the whole event                                 cascade    nutau_cc
    nc                     the whole event                                 cascade    nc
The muon and the hadronic cascade of a nu_mu CC interaction cannot be told apart in these files (hit_parent is 0 for both),
so a nu_mu CC event is one particle.  A particle is a target only if it made at least --min-pulses pulses (GLOW:
particles that leave a deposit).
Incidence matrix (HGPflow / GLOW): inc[i, p] = charge of node i made by particle p / charge of node i.  From hit_parent
(every pulse one particle's) in the older hits files; from the per-pulse light fractions hit_frac [P, 3] of siren_to_npz.py
(2026-11-30) when present: a pulse then contributes its charge times the share of its light each particle made, so a cluster
that mixes two sources gets a soft incidence (change 1).  Noise pulses carry hit_parent 0 in the oscNext files and are
counted with the neutrino particle; in the SIREN files they belong to nobody (hit_parent 2, hit_frac NaN).
--labels source3 (change 2, SIREN files only): three physics objects, nu_muon (the muon lepton of the interaction, E_lep_gev /
lep_dir), nu_hadrons (its hadronic cascade, E_had_gev / had_dir) and muon (the coincident muon).

Node features (F_NAMES, all O(1); no truth, no hypothesis fit):
    centroid / 500 m, centroid relative to the charge centre of the event / 200 m, log1p charge / pulses / DOMs,
    first and charge-weighted mean time relative to the charge-median time of the event / 1000 ns, duration / 1000 ns,
    spatial extent / 50 m, linearity, principal axis oriented along increasing time (0 for a single DOM), apparent speed
    along it / 0.3 m/ns, largest pulse / cluster charge, cluster charge / event charge
Events with more than --max-nodes clusters keep the hardest ones (clusters are numbered by decreasing charge).
--R 0 (2026-11-30): no clustering at all, every pulse is its own node (numbered by decreasing charge; pulse_labels()), so the
model predicts the light fraction of every particle in every pulse; --max-nodes then caps the pulses per event.

Output  <out>/nodes_<stem>.npz
  per node    feat float32 [M, F], pos [M, 3] (centroid, m), t [M] (charge-weighted mean time, ns from the first pulse),
              q [M] (PE), inc float32 [M, P_MAX]
  per event   offsets [N + 1], p_class int8 [N, P_MAX] (index into classes, -1 no particle), p_logE [N, P_MAX]
              (log10 GeV), p_dir [N, P_MAX, 3], p_q [N, P_MAX] (true charge, all pulses), p_npulse [N, P_MAX],
              and bookkeeping for the scoring: event, truth_class, E_vis_gev, E_mu_gev, n_hits, qtot, n_dropped
  R, sample, labels, feature_names, classes
"""
import argparse, glob, os, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
P_MAX = 3                                          # truth particle slots per event (was 2 until 2026-11-30; source3 needs 3)
LABELS = {"topology": ["cascade", "track"], "flavour": ["nue_cc", "numu_cc", "nutau_cc", "nc", "muon"],
          "oscnext": ["track", "cascade_nc", "cascade_cc_e", "cascade_cc_tau"], "source": ["neutrino", "muon"],
          "source3": ["nu_muon", "nu_hadrons", "muon"],
          "lephad": ["lepton", "hadrons"],                  # charged lepton (e / mu / tau + descendants) vs hadronic cascade, any flavour; NC = hadrons only (antikt_flavor_physics, 2026-12-01)
          "veto3": ["cascade", "starting_track", "entering_track"],   # WhaT starting-track veto (../../WhaT/match_what.py, 2026-12-08)
          "nuvsmu": ["neutrino", "muon"]}   # WhaT: lepton + hadrons = one neutrino object vs the through-going (cosmic / MuonGun) muon (2026-12-09)
# "source": who made the light, the neutrino interaction (whatever its flavour) or the coincident muon.  Same slot order as
# "topology" (slot 0 = neutrino, 1 = muon), so a cascade/track checkpoint applied to "source" nodes reads neutrino as its
# cascade class and muon as its track class (the SIREN numu CC + muon sample, where the neutrino makes a track too).
# "oscnext": the event classes of the whole oscNext sample: nu_mu CC = track (muon + hadronic cascade, one particle in these
# files), NC = cascade_nc, nu_e CC = cascade_cc_e, nu_tau CC = cascade_cc_tau; the coincident muon of the coinc sample = track
OSCNEXT = {"numu_cc": "track", "muon": "track", "nc": "cascade_nc", "nue_cc": "cascade_cc_e", "nutau_cc": "cascade_cc_tau"}
# sample -> truth particles: (topology class, flavour class, pulse share, energy key, direction key).  The pulse share is the
# hit_parent value of its pulses (hard) or, for the SIREN files with hit_frac, the tuple of hit_frac columns it owns (soft).
NU = ("E_vis_gev", "nu_dir")
PARTICLES = {"coinc": [("cascade", "nue_cc", 0, *NU), ("track", "muon", 1, "E_mu_gev", "mu_dir")],
             "numucc": [("track", "numu_cc", 0, *NU)], "numu_cc": [("track", "numu_cc", 0, *NU)],
             "nue_cc": [("cascade", "nue_cc", 0, *NU)], "nutau_cc": [("cascade", "nutau_cc", 0, *NU)], "nc": [("cascade", "nc", 0, *NU)],
             "data": [("cascade", "nc", 0, *NU)],                  # real data (data_to_npz.py): dummy truth, one placeholder particle
             "coinc_siren": [("track", "numu_cc", (0, 1), *NU), ("track", "muon", (2,), "E_mu_gev", "mu_dir")],   # siren_to_npz.py: numu CC + same-direction muon
             "numu_nugen": [("track", "numu_cc", (0, 1), *NU)],
             "numu_tc": [("track", "numu_cc", (0,), "E_lep_gev", "lep_dir"), ("cascade", "numu_cc", (1,), "E_had_gev", "had_dir")],
             # antikt_flavor_physics/flavor_to_npz_3ns.py: hit_frac column 0 = charged lepton, 1 = hadrons; --labels lephad (class = lepton for column (0,), hadrons for (1,))
             "nue_lh": [("cascade", "nue_cc", (0,), "E_lep_gev", "lep_dir"), ("cascade", "nue_cc", (1,), "E_had_gev", "had_dir")],
             "numu_lh": [("track", "numu_cc", (0,), "E_lep_gev", "lep_dir"), ("cascade", "numu_cc", (1,), "E_had_gev", "had_dir")],
             "nutau_lh": [("cascade", "nutau_cc", (0,), "E_lep_gev", "lep_dir"), ("cascade", "nutau_cc", (1,), "E_had_gev", "had_dir")],
             "nc_lh": [("cascade", "nc", (1,), "E_had_gev", "had_dir")]}   # neutrino-only numu CC as track (lepton) + cascade (hadrons), --labels topology (2026-12-01)                                                   # siren_3ns/nugen_to_npz_3ns.py: neutrino-only numu CC with hit_frac (2026-12-01)
# coinc_siren hit_parent: 0 = neutrino, 1 = coincident muon, 2 = noise / no MC pulse matched (belongs to no particle);
# hit_frac columns 0 nu_muon, 1 nu_hadrons, 2 coincident muon
PARTICLES3 = {"coinc_siren": [("track", "nu_muon", (0,), "E_lep_gev", "lep_dir"), ("cascade", "nu_hadrons", (1,), "E_had_gev", "had_dir"),
                              ("track", "muon", (2,), "E_mu_gev", "mu_dir")],
              "numu_nugen": [("track", "nu_muon", (0,), "E_lep_gev", "lep_dir"), ("cascade", "nu_hadrons", (1,), "E_had_gev", "had_dir")]}
# WhaT (../../WhaT/match_what.py): hit_frac columns 0 lepton, 1 hadrons, 2 other (cosmic overlay / MuonGun muon); sample = Alex's truth morphology
PARTICLES_VETO = {"veto_start": [("starting_track", "-", (0,), "E_lep_gev", "lep_dir"), ("cascade", "-", (1,), "E_had_gev", "had_dir"),
                                 ("entering_track", "-", (2,), "E_oth_gev", "oth_dir")],
                  "veto_enter": [("entering_track", "-", (0,), "E_lep_gev", "lep_dir"), ("cascade", "-", (1,), "E_had_gev", "had_dir"),
                                 ("entering_track", "-", (2,), "E_oth_gev", "oth_dir")],
                  "veto_casc": [("cascade", "-", (1,), "E_had_gev", "had_dir"), ("entering_track", "-", (2,), "E_oth_gev", "oth_dir")],
                  "veto_mgun": [("entering_track", "-", (2,), "E_oth_gev", "oth_dir")]}
_NUVSMU = [("neutrino", "-", (0, 1), "E_nu_gev", "nu_dir"), ("muon", "-", (2,), "E_oth_gev", "oth_dir")]   # hit_frac lepton + hadrons | other
PARTICLES_NUVSMU = {s: _NUVSMU for s in ("veto_start", "veto_enter", "veto_casc", "li_bal")}   # MuonGun (veto_enter): no neutrino -> muon slot only; li_bal = WhaT build_li_bal.py
SOURCE3 = {"nu_muon": "nu_muon", "nu_hadrons": "nu_hadrons", "muon": "muon"}
F_NAMES = ["x", "y", "z", "dx", "dy", "dz", "log1p_q", "log1p_npulse", "log1p_ndom", "t_first", "t_mean", "duration",
           "extent", "linearity", "ax", "ay", "az", "speed", "qmax_frac", "q_frac"]
N_DOM = 5160


def pulse_labels(d, n_events=None):
    """R = 0: the node label of every pulse = its rank in charge within the event (0 = the hardest pulse)"""
    off = d["offsets"]; N = len(off) - 1 if n_events is None else n_events; P = int(off[N]); q = d["hits"][:P, 4]
    ev = np.repeat(np.arange(N), np.diff(off[:N + 1])); lab = np.empty(P, np.int64)
    order = np.lexsort((-q, ev)); lab[order] = np.arange(P) - np.repeat(off[:N], np.diff(off[:N + 1]))
    return lab


def build_nodes(d, labels, min_pulses=1, max_nodes=256, limit=0, scheme="topology"):
    """nodes and targets of one hits file d (np.load of a part) for the per-pulse anti-kT labels of step 1"""
    classes = LABELS[scheme]
    off = d["offsets"]; N = len(off) - 1
    if limit:
        N = min(N, limit)
    N = min(N, np.searchsorted(off, len(labels), "right") - 1)       # the cluster file may hold fewer events (--limit)
    off = off[:N + 1]; P = int(off[N])
    assert N > 0 and np.diff(off).min() > 0, "an event without pulses"
    hits = d["hits"][:P].astype(np.float64); x, t, q = hits[:, :3], hits[:, 3], hits[:, 4]
    dom, par, lab = d["hit_dom"][:P].astype(np.int64), d["hit_parent"][:P], labels[:P].astype(np.int64)
    ev = np.repeat(np.arange(N), np.diff(off))
    ncl = np.maximum.reduceat(lab, off[:-1]) + 1                     # clusters per event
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
    # ---- truth particles and the incidence matrix
    sample = str(d["sample"])
    table = PARTICLES3 if scheme == "source3" else PARTICLES_VETO if scheme == "veto3" else PARTICLES_NUVSMU if scheme == "nuvsmu" else PARTICLES
    if sample not in table:
        raise SystemExit(f"unknown sample {sample!r} for --labels {scheme}: add its truth particles to {'PARTICLES3' if scheme == 'source3' else 'PARTICLES'}")
    frac = np.nan_to_num(d["hit_frac"][:P].astype(np.float64)) if "hit_frac" in d.files else None   # soft per-pulse truth (SIREN, 2026-11-30)
    p_class = np.full((N, P_MAX), -1, np.int8); p_logE = np.full((N, P_MAX), np.nan); p_dir = np.full((N, P_MAX, 3), np.nan)
    p_q = np.zeros((N, P_MAX)); p_np = np.zeros((N, P_MAX), np.int32); inc = np.zeros((M, P_MAX), np.float32)
    for slot, (topology, flavour, parent, ekey, dkey) in enumerate(table[sample]):
        cls = classes.index(topology if scheme in ("topology", "veto3", "nuvsmu") else flavour if scheme == "flavour"
                            else ("muon" if flavour == "muon" else "neutrino") if scheme == "source" else SOURCE3[flavour] if scheme == "source3"
                            else ("lepton" if parent == (0,) else "hadrons") if scheme == "lephad"
                            else OSCNEXT[flavour])
        if isinstance(parent, tuple):                                  # SIREN: hit_frac columns (soft) or, in older files, hit_parent 0 / 1
            if frac is not None: w = frac[:, list(parent)].sum(1)
            else: w = (par == (1 if parent == (2,) else 0)).astype(np.float64)
            if scheme == "source3" and frac is None: raise SystemExit("--labels source3 needs hit_frac in the hits file (rerun siren_to_npz.py)")
        else:
            w = (par == parent).astype(np.float64)
        mine = w > 0.5                                                 # majority pulses: a target needs min_pulses of them
        npul = np.bincount(ev[mine], minlength=N); ok = npul >= min_pulses
        E = d[ekey][:N].astype(np.float64); ok &= np.isfinite(E) & (E > 0)
        u = d[dkey][:N].astype(np.float64); u = u / np.linalg.norm(u, axis=1, keepdims=True)
        p_class[ok, slot] = cls; p_logE[ok, slot] = np.log10(E[ok]); p_dir[ok, slot] = u[ok]
        p_q[:, slot] = np.bincount(ev, q * w, N); p_np[:, slot] = npul
        inc[:, slot] = np.where(ok[node_ev], np.bincount(g, q * w, M) / qn, 0.0)
    # ---- events with too many clusters keep the hardest ones (label = rank in charge)
    rank = np.arange(M) - coff[node_ev]; keep = rank < max_nodes
    n_drop = ncl - np.minimum(ncl, max_nodes)
    nan = np.full(N, np.nan)
    return dict(feat=feat[keep].astype(np.float32), pos=c[keep].astype(np.float32), t=tm[keep].astype(np.float32),
                q=qn[keep].astype(np.float32), inc=inc[keep], offsets=np.concatenate([[0], np.cumsum(np.minimum(ncl, max_nodes))]),
                p_class=p_class, p_logE=p_logE.astype(np.float32), p_dir=p_dir.astype(np.float32), p_q=p_q.astype(np.float32),
                p_npulse=p_np, event=np.arange(N, dtype=np.int32), truth_class=d["truth_class"][:N].astype(np.int8),
                E_vis_gev=d["E_vis_gev"][:N].astype(np.float32),
                E_mu_gev=(d["E_mu_gev"][:N] if "E_mu_gev" in d.files else nan).astype(np.float32),
                n_hits=np.diff(off).astype(np.int32), qtot=Q.astype(np.float32), n_dropped=n_drop.astype(np.int32),
                sample=sample, feature_names=np.array(F_NAMES), classes=np.array(classes))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--npz", required=True, nargs="+", help="hits files of step 0 (root_to_npz.py / he_to_npz.py); globs allowed")
    ap.add_argument("--clusters", default=os.path.join(BASE, "clusters"), help="step-1 output (anti-kT labels)")
    ap.add_argument("--R", type=int, default=20, help="anti-kT radius of the nodes (m): <clusters>/<stem>_R<R>.npz; 0 = every pulse a node")
    ap.add_argument("--labels", choices=sorted(LABELS), default="topology", help="classes of the truth particles (see above)")
    ap.add_argument("--out", default=None, help="default <BASE>/mf_nodes_R<R> (topology) or <BASE>/mf_nodes_R<R>_flavour")
    ap.add_argument("--min-pulses", type=int, default=1, help="a truth particle needs this many pulses to be a target")
    ap.add_argument("--max-nodes", type=int, default=256)
    ap.add_argument("--limit", type=int, default=0, help="first N events of every part (tests)")
    ap.add_argument("--overwrite", action="store_true", help="redo parts whose output exists")
    a = ap.parse_args()
    out = a.out or os.path.join(BASE, f"mf_nodes_R{a.R}" + ("" if a.labels == "topology" else f"_{a.labels}")); os.makedirs(out, exist_ok=True)
    classes = LABELS[a.labels]
    paths = sorted(set(sum([glob.glob(p) for p in a.npz], [])))
    if not paths:
        raise SystemExit(f"no hits file matches {a.npz}")
    for p in paths:
        stem = os.path.basename(p)[:-4]; dst = os.path.join(out, f"nodes_{stem}.npz")
        if os.path.exists(dst) and not a.overwrite:
            print(f"{stem}: exists, skipped (--overwrite to redo)", flush=True); continue
        t0 = time.time()
        d = np.load(p, allow_pickle=False)
        labels = pulse_labels(d) if a.R == 0 else np.load(os.path.join(a.clusters, f"{stem}_R{a.R}.npz"))["labels"]
        z = build_nodes(d, labels, a.min_pulses, a.max_nodes, a.limit, a.labels)
        np.savez_compressed(dst, R=a.R, min_pulses=a.min_pulses, labels=a.labels, **z)
        n = np.diff(z["offsets"]); ok = z["p_class"] >= 0
        mixed = np.mean((z["inc"].max(1) < 0.9) & (z["inc"].sum(1) > 0))
        print(f"{stem}: {len(n)} events, {n.sum()} nodes (mean {n.mean():.1f}, max {n.max()}), particles "
              + ", ".join(f"{classes[k]} {int(np.sum(z['p_class'][ok] == k))}" for k in range(len(classes)) if np.any(z["p_class"][ok] == k))
              + f", mixed nodes {100 * mixed:.1f} %, truncated events {int(np.sum(z['n_dropped'] > 0))}, {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
