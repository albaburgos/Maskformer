"""Balanced, energy-matched sample for the MaskFormer: every SIREN coincident event (numu CC + muon, two particles) plus the
same number of neutrino-only numu CC events (he150_npz/he_numu_cc_part_*, one particle) drawn per 0.1 dex E_vis bin
(E_vis = E_nu for both), in a random order, written as npz_balanced/numu_cc_part_NNNN.npz; the coincident parts are symlinked
(npz_balanced/coinc_siren_part_NNNN.npz -> npz_siren/) and so are their R = 5 clusters into clusters_balanced/.

  python maskformer/build_balanced.py [--seed 0 --per-part 310]
"""
import argparse, glob, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); BASE = os.path.dirname(HERE)


def subset(d, idx):
    """the events idx (sorted) of a hits npz as a dict of arrays"""
    off = d["offsets"]; N = len(off) - 1; P = int(off[-1]); out = {}
    hsel = np.concatenate([np.arange(off[i], off[i + 1]) for i in idx]) if len(idx) else np.zeros(0, int)
    for k in d.files:
        v = d[k]
        if k == "offsets": out[k] = np.concatenate([[0], np.cumsum(off[idx + 1] - off[idx])]).astype(np.int64)
        elif v.ndim >= 1 and v.shape[0] == P and k.startswith("hit"): out[k] = v[hsel]
        elif v.ndim >= 1 and v.shape[0] == N: out[k] = v[idx]
        else: out[k] = v
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--siren", default=os.path.join(BASE, "npz_siren")); ap.add_argument("--numu", default=os.path.join(BASE, "he150_npz"))
    ap.add_argument("--out", default=os.path.join(BASE, "npz_balanced")); ap.add_argument("--clusters-out", default=os.path.join(BASE, "clusters_balanced"))
    ap.add_argument("--clusters-siren", default=os.path.join(BASE, "clusters_siren")); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--per-part", type=int, default=310); ap.add_argument("--dex", type=float, default=0.1)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); os.makedirs(a.clusters_out, exist_ok=True); rng = np.random.default_rng(a.seed)
    sf = sorted(glob.glob(os.path.join(a.siren, "coinc_siren_part_*.npz"))); Es = np.concatenate([np.load(f)["E_vis_gev"] for f in sf])
    nf = sorted(glob.glob(os.path.join(a.numu, "he_numu_cc_part_*.npz"))); nd = [np.load(f) for f in nf]
    En = np.concatenate([d["E_vis_gev"] for d in nd]); src = np.concatenate([np.full(len(d["E_vis_gev"]), k) for k, d in enumerate(nd)])
    loc = np.concatenate([np.arange(len(d["E_vis_gev"])) for d in nd])
    lo = np.floor(np.log10(min(Es.min(), En.min())) / a.dex) * a.dex; edges = np.arange(lo, np.log10(max(Es.max(), En.max())) + a.dex, a.dex)
    bs, bn = np.digitize(np.log10(Es), edges), np.digitize(np.log10(En), edges); pick = []
    short = 0
    for b in np.unique(bs):
        want = int(np.sum(bs == b)); have = np.flatnonzero(bn == b)
        if len(have) < want: short += want - len(have)
        pick.extend(rng.choice(have, min(want, len(have)), replace=False).tolist())
    pick = np.array(pick); rng.shuffle(pick)
    print(f"siren {len(Es)} events in {len(np.unique(bs))} bins of {a.dex} dex; numu CC pool {len(En)}; picked {len(pick)} (short by {short})")
    for p in range(int(np.ceil(len(pick) / a.per_part))):
        sel = pick[p * a.per_part:(p + 1) * a.per_part]; parts = {}
        for k in np.unique(src[sel]):
            idx = np.sort(loc[sel[src[sel] == k]]); parts[k] = subset(nd[k], idx)
        keys = parts[list(parts)[0]].keys(); out = {}
        for key in keys:
            vs = [parts[k][key] for k in sorted(parts)]
            if key == "offsets":
                o = [0]
                for v in vs: o.extend((v[1:] + o[-1]).tolist())
                out[key] = np.array(o, np.int64)
            elif vs[0].ndim >= 1 and vs[0].shape[0] in (len(parts[list(parts)[0]]["offsets"]) - 1, parts[list(parts)[0]]["offsets"][-1]) and key != "sample":
                out[key] = np.concatenate(vs)
            else: out[key] = vs[0]
        out["src_part"] = np.concatenate([np.full(len(parts[k]["offsets"]) - 1, k, np.int32) for k in sorted(parts)])
        out["n_pulses"] = np.diff(out["offsets"]).astype(np.int32)
        dst = os.path.join(a.out, f"numu_cc_part_{p:04d}.npz"); np.savez_compressed(dst, **out)
        print(f"wrote {dst}: {len(out['offsets']) - 1} events, {out['offsets'][-1]} pulses")
    for f in sf:
        b = os.path.basename(f); l = os.path.join(a.out, b)
        if not os.path.exists(l): os.symlink(os.path.abspath(f), l)
        for c in glob.glob(os.path.join(a.clusters_siren, b[:-4] + "_R5*")) + glob.glob(os.path.join(a.clusters_siren, b[:-4] + "_antikt.json")):
            l = os.path.join(a.clusters_out, os.path.basename(c))
            if not os.path.exists(l): os.symlink(os.path.abspath(c), l)
    print("linked", len(sf), "coincident parts and their R = 5 clusters")


if __name__ == "__main__":
    main()
