"""Input preparation for pf_NCCC.py: oscNext high-energy events -> the sparse npz format of npz_hits/ (one file per class).

  python pandora/he_to_npz.py --src ../wavepid_format_he --out he_npz --emin 1000 --emax 100000
  python pandora/he_to_npz.py --out he150_npz --emin 150 --emax 1e9 --per-part 2000     # all events > 150 GeV, in parts
  python pandora/he_to_npz.py --src ../wavepid_format ../wavepid_format_he --out allE_npz --emin 5 --emax 1e9 \
                              --per-part 2000 --shuffle 0                                 # whole oscNext sample, 5 GeV - 10 TeV

Reads the slim wavepid parts of the oscNext E_vis > 150 GeV conversion (oscnext_{nc,nue_cc,numu_cc,nutau_cc}/part_NNNN_*),
keeps the events with emin <= E_vis < emax (GeV), and writes <out>/he_<class>.npz (or, with --per-part n,
<out>/he_<class>_part_NNNN.npz of n events each, in source order, or in a random order with --shuffle <seed> so that
every part spans the whole energy range; several --src directories are concatenated) with the layout pf_cluster.py and
pf_fit.py read:
  hits float32 [P,5] (x, y, z, t from the first pulse, charge), hit_dom int16, hit_parent int8 (all 0), offsets int64,
  sample, t_first_ns, truth_class (oscNext: 0 nue CC, 1 numu CC, 2 nutau CC, 3 NC), interaction (1 CC, 2 NC),
  primary_pdg, E_vis_gev, E_nu_gev, vertex [N,3], nu_dir [N,3], n_pulses, n_doms, src_part, src_eventID
and <out>/doms_xyz.npy.  Truth is bookkeeping only (scoring columns).
"""
import argparse, glob, json, os, re
import numpy as np, pandas as pd, uproot

HERE = os.path.dirname(os.path.abspath(__file__))
CLASSES = ["nc", "nue_cc", "numu_cc", "nutau_cc"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", nargs="+", default=[os.path.join(HERE, "..", "..", "wavepid_format_he")])
    ap.add_argument("--shuffle", type=int, default=None, help="seed: shuffle the events of each class before splitting into parts")
    ap.add_argument("--out", default=os.path.join(HERE, "..", "he_npz"))
    ap.add_argument("--emin", type=float, default=1000.0); ap.add_argument("--emax", type=float, default=1e5)
    ap.add_argument("--per-part", type=int, default=0, help="events per output file (0 = one file per class)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    xyz = None
    for c in CLASSES:
        H, D, P, OFF, ev = [], [], [], [0], []
        for csvf in [f for src in a.src for f in sorted(glob.glob(os.path.join(src, f"oscnext_{c}", "part_*_profile_params.csv")))]:
            stem = csvf[:-len("_profile_params.csv")]; part = int(re.search(r"part_(\d+)", stem).group(1))
            csv = pd.read_csv(csvf)
            csv = csv[(csv.E_vis_gev >= a.emin) & (csv.E_vis_gev < a.emax)]
            if csv.empty:
                continue
            if xyz is None:
                doms = json.load(open(stem + "_doms.json"))
                xyz = np.array([[d["x"], d["y"], d["z"]] for d in sorted(doms, key=lambda d: d["moduleID"])], np.float32)
            h = uproot.open(stem + "_hits.root")["PhotonHits"].arrays(["eventID", "hitTime", "charge", "moduleID"], library="np")
            order = np.argsort(h["eventID"], kind="stable"); eid = h["eventID"][order]
            for _, r in csv.iterrows():
                s, f = np.searchsorted(eid, r.eventID, "left"), np.searchsorted(eid, r.eventID, "right")
                if f == s:
                    continue
                idx = order[s:f]; idx = idx[np.argsort(h["hitTime"][idx], kind="stable")]
                t = h["hitTime"][idx]; m = h["moduleID"][idx].astype(np.int64)
                H.append(np.column_stack([xyz[m], (t - t[0]).astype(np.float32), h["charge"][idx].astype(np.float32)]))
                D.append(m.astype(np.int16)); P.append(np.zeros(len(m), np.int8)); OFF.append(OFF[-1] + len(m))
                ev.append(dict(t_first_ns=float(t[0]), truth_class=int(r.truth_class), interaction=int(r.interaction),
                               primary_pdg=int(r.primary_pdg), E_vis_gev=r.E_vis_gev, E_nu_gev=r.primary_energy_gev,
                               vx=r.vx, vy=r.vy, vz=r.vz, dx=r.nu_dx, dy=r.nu_dy, dz=r.nu_dz,
                               n_pulses=len(m), n_doms=len(np.unique(m)), src_part=part, src_eventID=int(r.eventID)))
        if not ev:
            print(f"he_{c}: no events in {a.src}", flush=True); continue
        if a.shuffle is not None:
            perm = np.random.default_rng(a.shuffle).permutation(len(ev))
            H = [H[i] for i in perm]; D = [D[i] for i in perm]; P = [P[i] for i in perm]; ev = [ev[i] for i in perm]
            OFF = np.concatenate([[0], np.cumsum([len(m) for m in D])])
        E = pd.DataFrame(ev); OFF = np.asarray(OFF, np.int64); Hc = np.concatenate(H).astype(np.float32)
        Dc, Pc = np.concatenate(D), np.concatenate(P)
        n = a.per_part or len(E)
        for k, lo in enumerate(range(0, len(E), n)):
            hi = min(lo + n, len(E)); s_, f_ = OFF[lo], OFF[hi]; X = E.iloc[lo:hi]
            name = f"he_{c}_part_{k:04d}.npz" if a.per_part else f"he_{c}.npz"
            np.savez_compressed(os.path.join(a.out, name), hits=Hc[s_:f_], hit_dom=Dc[s_:f_], hit_parent=Pc[s_:f_],
                                offsets=OFF[lo:hi + 1] - s_, sample=c, t_first_ns=X.t_first_ns.to_numpy(),
                                truth_class=X.truth_class.to_numpy(np.int8), interaction=X.interaction.to_numpy(np.int8),
                                primary_pdg=X.primary_pdg.to_numpy(np.int32), E_vis_gev=X.E_vis_gev.to_numpy(),
                                E_nu_gev=X.E_nu_gev.to_numpy(), vertex=X[["vx", "vy", "vz"]].to_numpy(),
                                nu_dir=X[["dx", "dy", "dz"]].to_numpy(), n_pulses=X.n_pulses.to_numpy(),
                                n_doms=X.n_doms.to_numpy(), src_part=X.src_part.to_numpy(), src_eventID=X.src_eventID.to_numpy())
        print(f"he_{c}: {len(E)} events in {k + 1} file(s), {OFF[-1]} pulses, E_vis {E.E_vis_gev.min():.0f}-{E.E_vis_gev.max():.0f} GeV",
              flush=True)
    np.save(os.path.join(a.out, "doms_xyz.npy"), xyz)


if __name__ == "__main__":
    main()
