"""WhaT reco-truth stage 2 (numpy): extract_what.py dumps -> soft truth of every SRT pulse -> MaskFormer hits files (pf_nodes.py, --labels veto3).

Matching = meows two-step association of ../common/recotruth/match.py (step1 / step2 imported unchanged; windows of meows globals.py).
Shares of a matched reco pulse over three objects from the exact PE counts of the MC pulses in its window (afterpulse-only windows: the
afterpulses' parents):  f = [lepton, hadrons, other] / total;  NaN row = no MC pulse in the window (noise / unknown).
Event = one InIceSplit split (stage-3 event).  Sample by Alex's truth morphology (m1 parquet; 0 cascade, 1 starting track, 2 throughgoing,
3 stopping, 4 uncontained, 5 bundle) -> object classes of pf_nodes.py --labels veto3 (cascade, starting_track, entering_track):
    veto_start   morphology 1        lepton -> starting_track, hadrons -> cascade, other -> entering_track
    veto_enter   morphology 2-5 + MuonGun (no m1, morphology -2: only the muon, other -> entering_track)
                                     lepton -> entering_track, hadrons -> cascade, other -> entering_track
    veto_casc    morphology 0        lepton light merged into the hadrons column (one cascade), other -> entering_track
Events with morphology -1 (no label) are dropped (counted).  --max-per-stream caps the events of every dump prefix (dataset_interaction)
at random (seed 0) so that the low-energy sets do not dominate; 0 = all.
Hits files <out>/npz/<sample>_part_XXXX.npz (pf_nodes.py layout): hits [P, 5] (DOM x, y, z, t - t_first, q), hit_dom, hit_frac [P, 3],
hit_parent (0 matched / 2 noise), offsets, event truth + keys (run, event_id, sub_event_id, morphology, stream).

  python match_what.py --dumps "<study>/dump/*.npz" --out <study> [--parts 4] [--max-per-stream 15000]
"""
import argparse, glob, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common", "recotruth"))
from match import key, sub, step1, step2, cs, pct, PE_WIN, ATWD_WIN, FADC_WIN, DOMS_XYZ   # noqa: E402

SAMPLE_OF = {0: "veto_casc", 1: "veto_start", 2: "veto_enter", 3: "veto_enter", 4: "veto_enter", 5: "veto_enter", -2: "veto_enter"}   # MuonGun = entering muons (Alba 2026-12-08)


def load(paths, cap, seed=0):
    """concatenate dumps: Q-frame indices and split indices made global; optional cap of splits per stream (dump-file prefix)"""
    out, qb, sb, keep_s = {}, 0, 0, []
    streams = {}
    for p in paths: streams.setdefault(os.path.basename(p).rsplit("_", 1)[0], []).append(p)
    rng = np.random.default_rng(seed); chosen = {}
    for s, ps in streams.items():
        n = [len(np.load(p)["s_q"]) for p in ps]; tot = sum(n)
        pick = np.sort(rng.choice(tot, cap, replace=False)) if cap and tot > cap else np.arange(tot)
        o = np.r_[0, np.cumsum(n)]
        for p, a, b in zip(ps, o[:-1], o[1:]): chosen[p] = pick[(pick >= a) & (pick < b)] - a
    for p in paths:
        d = np.load(p, allow_pickle=False); stream = os.path.basename(p).rsplit("_", 1)[0]
        ns = len(d["s_q"]); m = np.zeros(ns, bool); m[chosen[p]] = True; keep_s.append(m)
        qsel = np.zeros(len(d["q_run"]), bool); qsel[d["s_q"][m]] = True          # heavy per-pulse arrays: only the chosen splits' Q frames
        for k in d.files:
            if k[:3] in ("pe_", "mc_", "rc_") or k[:2] in ("q_", "s_") or k in ("nu_pdg", "interaction", "E_nu_gev", "E_lep_gev", "lep_dir", "lep_type",
                                                                        "E_had_gev", "had_dir", "vertex", "nu_dir", "E_oth_gev", "oth_dir",
                                                                        "has_idmap", "n_unknown_pid", "morphology", "event_class"):
                v = d[k]
                if k[:3] in ("pe_", "mc_"): v = v[qsel[d[k[:3] + "ev"]]]
                elif k[:3] == "rc_": v = v[m[d["rc_split"]]]
                if k.endswith("_ev") or k == "s_q": v = v + qb
                if k == "rc_split": v = v + sb
                out.setdefault(k, []).append(v)
        out.setdefault("s_stream", []).append(np.full(ns, stream))
        qb += len(d["q_run"]); sb += ns
    D = {k: np.concatenate(v) for k, v in out.items()}
    return D, np.concatenate(keep_s), streams


def shares3(M, i0, i1):
    w = lambda k: (lambda C: C[i1] - C[i0])(cs(M[k].astype(float)))
    n = {k: w(k) for k in ["pe_lep", "pe_had", "pe_oth", "ap_lep", "ap_had", "ap_oth"]}
    pe = np.stack([n["pe_lep"], n["pe_had"], n["pe_oth"]], 1); ap = np.stack([n["ap_lep"], n["ap_had"], n["ap_oth"]], 1)
    use_pe = pe.sum(1) > 0; use_ap = ~use_pe & (ap.sum(1) > 0); matched = i1 > i0
    F = np.full((len(i0), 3), np.nan)
    F[use_pe] = pe[use_pe] / pe[use_pe].sum(1, keepdims=True); F[use_ap] = ap[use_ap] / ap[use_ap].sum(1, keepdims=True)
    F[~matched] = np.nan; F[matched & ~use_pe & ~use_ap] = np.nan
    return F


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dumps", required=True); ap.add_argument("--out", required=True); ap.add_argument("--parts", type=int, default=4)
    ap.add_argument("--min-pulses", type=int, default=3); ap.add_argument("--max-per-stream", type=int, default=0)
    ap.add_argument("--tag", default="", help="output name tag (one job per stream: npz/<sample>_<tag>_part_XXXX.npz, report_<tag>.md)")
    a = ap.parse_args(); os.makedirs(os.path.join(a.out, "npz"), exist_ok=True)
    paths = sorted(glob.glob(a.dumps))
    if not paths: raise SystemExit(f"no dumps match {a.dumps}")
    D, keep_s, streams = load(paths, a.max_per_stream)
    pkey, P = sub(D, "pe_"); mkey, M = sub(D, "mc_")
    R = {k[3:]: D[k] for k in D if k.startswith("rc_")}; o = np.argsort(key(R["ev"], R["dom"], R["t"]), kind="stable"); R = {k: v[o] for k, v in R.items()}
    mc_label, _ = step1(pkey, P, mkey, M, PE_WIN)
    label, i0, i1, n_sig = step2(mkey, M, mc_label, R, ATWD_WIN, FADC_WIN)
    F = shares3(M, i0, i1)
    # ---- events = splits
    doms = np.load(DOMS_XYZ).astype(np.float64)
    o = np.lexsort((R["t"], R["split"])); sp = R["split"][o]
    starts = np.r_[0, np.flatnonzero(np.diff(sp)) + 1] if len(sp) else np.zeros(0, int); ends = np.r_[starts[1:], len(sp)]
    morph = D["morphology"]; q_of = D["s_q"]; by = {}; dropped = {"no_label": 0, "few_pulses": 0, "cap": int((~keep_s).sum())}
    for s, e in zip(starts, ends):
        k = int(sp[s])
        if not keep_s[k]: continue
        if e - s < a.min_pulses: dropped["few_pulses"] += 1; continue
        smp = SAMPLE_OF.get(int(morph[k]))
        if smp is None: dropped["no_label"] += 1; continue
        by.setdefault(smp, []).append((s, e, k))
    L = [f"# WhaT reco-truth: {len(paths)} dumps, {len(D['q_run']):,} Q frames, {len(D['s_q']):,} splits; {len(R['t']):,} SRT pulses", "",
         f"Reco labels (meows): signal {pct(label == 0):.1f} %, unknown {pct(label == -1):.1f} %, noise {pct(label == 1):.1f} %; "
         f"matched pulses {pct(np.isfinite(F[:, 0])):.1f} %; dropped splits {dropped}; unknown-pid PEs {int(D['n_unknown_pid'].sum())}", "",
         "| sample | events | pulses | lepton % | hadrons % | other % | noise % of pulses |", "|---|---|---|---|---|---|---|"]
    for smp, evs in sorted(by.items()):
        idx = np.concatenate([o[s:e] for s, e, _ in evs]); f = np.nan_to_num(F[idx]); q = R["q"][idx]; lit = np.isfinite(F[idx, 0])
        L.append(f"| {smp} | {len(evs):,} | {len(idx):,} | " + " | ".join(f"{100 * (q * f[:, j]).sum() / max((q * lit).sum(), 1e-9):.1f}" for j in range(3))
                 + f" | {pct(~lit):.1f} |")
        for p, chunk in enumerate(np.array_split(np.arange(len(evs)), max(1, min(a.parts, len(evs))))):
            hits, hd, fr, off, ks = [], [], [], [0], []
            for i in chunk:
                s, e, k = evs[i]; j = o[s:e]; x = F[j].copy()
                if smp == "veto_casc": x[:, 1] = x[:, 0] + x[:, 1]; x[:, 0] = np.where(np.isfinite(x[:, 0]), 0.0, np.nan)
                hits.append(np.column_stack([doms[R["dom"][j].astype(np.int64)], R["t"][j] - R["t"][j][0], R["q"][j]]).astype(np.float32))
                hd.append(R["dom"][j].astype(np.int16)); fr.append(x.astype(np.float32)); off.append(off[-1] + e - s); ks.append(k)
            H, Fh, ks = np.concatenate(hits), np.concatenate(fr), np.array(ks); qq = q_of[ks]; ofs = np.array(off, np.int64); lit = np.isfinite(Fh[:, 0])
            fz = np.nan_to_num(Fh); evq = lambda w: np.add.reduceat(H[:, 4] * w, ofs[:-1]).astype(np.float64)
            Ec = np.where(np.isfinite(D["E_had_gev"][qq]), D["E_had_gev"][qq], 0) + np.where((smp == "veto_casc") & np.isfinite(D["E_lep_gev"][qq]), D["E_lep_gev"][qq], 0)
            out = dict(hits=H, hit_dom=np.concatenate(hd), hit_frac=Fh, hit_parent=np.where(lit, 0, 2).astype(np.int8), offsets=ofs, sample=smp,
                       sources=np.array(["lepton", "hadrons", "other"]), n_pulses=np.diff(ofs).astype(np.int32),
                       truth_class=D["morphology"][ks].astype(np.int8), morphology=D["morphology"][ks], event_class=D["event_class"][ks],
                       run=D["q_run"][qq], event_id=D["q_event"][qq], sub_event_id=D["s_sub"][ks], stream=D["s_stream"][ks],
                       nu_pdg=D["nu_pdg"][qq], interaction=D["interaction"][qq], E_nu_gev=D["E_nu_gev"][qq], E_vis_gev=np.nan_to_num(D["E_nu_gev"][qq], nan=D["E_oth_gev"][qq]),
                       E_lep_gev=D["E_lep_gev"][qq], lep_dir=D["lep_dir"][qq], E_had_gev=np.where(Ec > 0, Ec, np.nan), had_dir=np.where(np.isfinite(D["had_dir"][qq]), D["had_dir"][qq], D["nu_dir"][qq]),
                       E_oth_gev=D["E_oth_gev"][qq], oth_dir=D["oth_dir"][qq], vertex=D["vertex"][qq], nu_dir=D["nu_dir"][qq],
                       q_lep_mc=evq(fz[:, 0]), q_had_mc=evq(fz[:, 1]), q_oth_mc=evq(fz[:, 2]), hits_source="reco_SRTInIcePulses_split")
            np.savez_compressed(os.path.join(a.out, "npz", f"{smp}_{a.tag}_part_{p:04d}.npz" if a.tag else f"{smp}_part_{p:04d}.npz"), **out)
    L += ["", "Streams: " + ", ".join(f"{s} {len(v)} dumps" for s, v in sorted(streams.items()))]
    open(os.path.join(a.out, f"report_{a.tag}.md" if a.tag else "report.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
