"""Reco-truth step 2 (numpy): extract.py dumps -> truth of every reco pulse -> hits files for pf_nodes.py.

  python match.py --dumps "<study>/dump/part_*.npz" --out <study> [--pulses srt] [--parts 4]

Two-step association of meows (record_mcpulse_truth_flags / record_reco_pulse_truth_flags; windows and codes of its globals.py):
 step 1  MCPE -> MC pulse   an MC pulse of source PE is signal if an MCPE of its DOM lies in [t + PE_WIN[0], t + PE_WIN[1]), else
                            noise; the other sources keep their flag.  (The input PEs are noise-free, so "noise" only flags PEs
                            that the PMT jitter put more than 8 ns before the pulse: --pe-win -30 8 removes them.)
 step 2  MC pulse -> reco   window [t + w0, t + w1) with w = ATWD_WIN if width < 6 ns else FADC_WIN: signal if it holds a signal
                            MC pulse, else the flag of the closest MC pulse in the window, else unknown.
Truth share of a matched reco pulse (at least one MC pulse in its window):
    share = N_PE(lepton) / (N_PE(lepton) + N_PE(hadrons))   from the exact photo-electron counts of the MC pulses in the window;
    windows that hold afterpulses only use the afterpulses' parents; NaN if the light is cosmic only or nothing matched.
    lepton = the track for numu CC, the e / tau shower for nue / nutau CC; NC events have no lepton (share 0).
Outputs
  <out>/npz/<sample>_part_XXXX.npz   hits files, --parts per sample (<flavour>_lh for CC, nc_lh for NC):
                                     hits [P, 5] (DOM x, y, z, t - t_first, charge; time-sorted per event), hit_dom, hit_frac [P, 3] =
                                     [share, 1 - share, 0] (NaN row = noise: the pulse belongs to no object), hit_parent (0 matched,
                                     2 noise), offsets, event truth.  Pulses: --pulses srt (SRTInIcePulses) or all (InIcePulses)
  <out>/labels.npz                   every reco and MC pulse: labels, shares, PE counts
  <out>/report.md                    matching statistics
"""
import argparse, glob, os
import numpy as np

PULSE_SOURCES = {"unknown": -1, "signal": 0, "noise": 1, "afterpulse": 2, "early_afterpulse": 3, "prepulse": 4,
                 "elastic_latepulse": 5, "inelastic_latepulse": 6}                        # meows globals.py
PE_WIN, ATWD_WIN, FADC_WIN = (-8.0, 30.0), (-10.0, 10.0), (-20.0, 30.0)                  # meows globals.py, ns
NAME = {v: k for k, v in PULSE_SOURCES.items()}
DUMP_SRC = np.array([0, 2, 3, 4, 5, 6])                  # extract.py source index (pe, afterpulse, ...) -> meows code (pe -> step 1)
DOMS_XYZ = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "doms_xyz.npy")      # maskformer/doms_xyz.npy: DOM positions [5160, 3]
SCALE, OFF = 1e6, 1e5                                    # composite (event, DOM, time) sort key; float64 keeps ~0.01 ns


def key(ev, dom, t): return (ev.astype(np.float64) * 6000 + dom) * SCALE + (t + OFF)
def cs(x): return np.concatenate([[0.0], np.cumsum(x)])
def pct(x): return 100.0 * np.mean(x) if len(x) else np.nan


def load(paths):
    """concatenate the extract.py dumps; event indices made global"""
    parts = [np.load(p, allow_pickle=False) for p in paths]; out, base = {}, 0
    for d in parts:
        for k in d.files:
            if k[:3] in ("pe_", "mc_", "rc_", "ev_"):
                v = d[k] + base if k.endswith("_ev") else d[k]; out.setdefault(k, []).append(v)
        base += len(d["ev_run"])
    return {k: np.concatenate(v) for k, v in out.items()}, parts


def sub(D, prefix):
    k = key(D[prefix + "ev"], D[prefix + "dom"], D[prefix + "t"]); o = np.argsort(k, kind="stable")
    return k[o], {n[len(prefix):]: v[o] for n, v in D.items() if n.startswith(prefix)}


def step1(pkey, P, mkey, M, win):
    """MC pulse label (meows codes) and number of PEs in its association window"""
    C_n = cs(P["npe"])
    j0 = np.searchsorted(pkey, key(M["ev"], M["dom"], M["t"] + win[0])); j1 = np.searchsorted(pkey, key(M["ev"], M["dom"], M["t"] + win[1]))
    n_pe = C_n[j1] - C_n[j0]
    lab = np.where(M["src"] == 0, np.where(n_pe > 0, 0, 1), DUMP_SRC[np.clip(M["src"], 0, 5)]).astype(np.int8); lab[M["src"] < 0] = -1
    return lab, n_pe


def step2(mkey, M, mc_label, R, atwd_win, fadc_win):
    """reco label, window bounds into the MC pulses, number of signal MC pulses in the window"""
    lo = np.where(R["atwd"], atwd_win[0], fadc_win[0]); hi = np.where(R["atwd"], atwd_win[1], fadc_win[1]); rk = key(R["ev"], R["dom"], R["t"])
    i0 = np.searchsorted(mkey, key(R["ev"], R["dom"], R["t"] + lo)); i1 = np.searchsorted(mkey, key(R["ev"], R["dom"], R["t"] + hi))
    sig = (mc_label == 0); C_sig = cs(sig); n_sig = C_sig[i1] - C_sig[i0]
    ic = np.searchsorted(mkey, rk); top = np.maximum(i1 - 1, i0)
    cand = np.minimum(np.stack([np.clip(ic - 1, i0, top), np.clip(ic, i0, top)], 1), len(mkey) - 1)
    best = cand[np.arange(len(cand)), np.abs(mkey[cand] - rk[:, None]).argmin(1)]
    label = np.where(n_sig > 0, 0, np.where(i1 > i0, mc_label[best], -1)).astype(np.int8)
    return label, i0, i1, n_sig


def shares(M, i0, i1):
    """lepton share of every reco pulse from the exact PE counts of the MC pulses in its window"""
    w = lambda k: (lambda C: C[i1] - C[i0])(cs(M[k].astype(float)))
    n = {k: w(k) for k in ["pe_lep", "pe_had", "pe_oth", "ap_lep", "ap_had", "ap_oth"]}
    matched = i1 > i0; use_pe = (n["pe_lep"] + n["pe_had"]) > 0; use_ap = ~use_pe & ((n["ap_lep"] + n["ap_had"]) > 0)
    sh = np.full(len(i0), np.nan)
    sh[use_pe] = (n["pe_lep"] / np.maximum(n["pe_lep"] + n["pe_had"], 1))[use_pe]
    sh[use_ap] = (n["ap_lep"] / np.maximum(n["ap_lep"] + n["ap_had"], 1))[use_ap]
    sh[~matched] = np.nan
    src = np.where(~matched, -1, np.where(use_pe, 0, np.where(use_ap, 1, 2))).astype(np.int8)
    return sh, src, n


def write_hits(out_dir, R, share, E, keep, parts, min_pulses, pulses_name):
    """hits files for pf_nodes.py, one series per sample; returns the report lines"""
    doms = np.load(DOMS_XYZ).astype(np.float64); os.makedirs(out_dir, exist_ok=True)
    o = np.lexsort((R["t"], R["ev"])); o = o[keep[o]]
    ev, dom, t, q, sh = R["ev"][o], R["dom"][o].astype(np.int64), R["t"][o], R["q"][o], share[o]
    starts = np.r_[0, np.flatnonzero(np.diff(ev)) + 1] if len(ev) else np.zeros(0, int); ends = np.r_[starts[1:], len(ev)]
    by_sample = {}
    for s, e in zip(starts, ends):
        if e - s >= min_pulses: by_sample.setdefault(str(E["ev_sample"][ev[s]]), []).append((s, e, int(ev[s])))
    EVK = [k[3:] for k in E if k != "ev_sample"]
    lines = []
    for sample, evs in sorted(by_sample.items()):
        for p, chunk in enumerate(np.array_split(np.arange(len(evs)), max(1, min(parts, len(evs))))):
            hits, hd, fr, off, rows = [], [], [], [0], []
            for i in chunk:
                s, e, r = evs[i]; x = sh[s:e]
                hits.append(np.column_stack([doms[dom[s:e]], t[s:e] - t[s], q[s:e]]).astype(np.float32)); hd.append(dom[s:e].astype(np.int16))
                fr.append(np.column_stack([x, 1.0 - x, np.where(np.isfinite(x), 0.0, np.nan)]).astype(np.float32)); off.append(off[-1] + e - s); rows.append(r)
            H, F, rows = np.concatenate(hits), np.concatenate(fr), np.array(rows); lit = np.isfinite(F[:, 0]); fz = np.nan_to_num(F); ofs = np.array(off, np.int64)
            out = {k: E["ev_" + k][rows] for k in EVK}
            evq = lambda w: np.add.reduceat(H[:, 4] * w, ofs[:-1]).astype(np.float64)
            out.update(hits=H, hit_dom=np.concatenate(hd), hit_frac=F, hit_parent=np.where(lit, 0, 2).astype(np.int8), offsets=ofs, sample=sample,
                       sources=np.array(["lepton", "hadrons", "coinc_muon"]), n_pulses=np.diff(ofs).astype(np.int32),
                       n_doms=np.array([len(np.unique(x)) for x in hd], np.int32), E_vis_gev=E["ev_E_nu_gev"][rows],
                       q_lep_mc=evq(fz[:, 0] * lit), q_had_mc=evq(fz[:, 1] * lit), hits_source=f"reco_{pulses_name}")
            fn = os.path.join(out_dir, f"{sample}_part_{p:04d}.npz"); np.savez_compressed(fn, **out)
            ql = (H[:, 4] * lit).sum()
            lines.append(f"- {os.path.basename(fn)}: {len(chunk)} events, {len(H):,} pulses (median {np.median(np.diff(ofs)):.0f} / event), "
                         f"noise {pct(~lit):.1f} %, charge lepton {100 * (H[:, 4] * fz[:, 0]).sum() / max(ql, 1e-9):.1f} % / hadrons "
                         f"{100 * (H[:, 4] * fz[:, 1]).sum() / max(ql, 1e-9):.1f} %")
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dumps", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--pulses", choices=["srt", "all"], default="srt"); ap.add_argument("--parts", type=int, default=4); ap.add_argument("--min-pulses", type=int, default=3)
    ap.add_argument("--pe-win", type=float, nargs=2, default=list(PE_WIN))
    ap.add_argument("--atwd-win", type=float, nargs=2, default=list(ATWD_WIN)); ap.add_argument("--fadc-win", type=float, nargs=2, default=list(FADC_WIN))
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    paths = sorted(glob.glob(a.dumps))
    if not paths: raise SystemExit(f"no dumps match {a.dumps}")
    D, parts = load(paths); E = {k: v for k, v in D.items() if k.startswith("ev_")}
    pkey, P = sub(D, "pe_"); mkey, M = sub(D, "mc_"); _, R = sub(D, "rc_")
    mc_label, n_pe_win = step1(pkey, P, mkey, M, a.pe_win)
    label, i0, i1, n_sig = step2(mkey, M, mc_label, R, a.atwd_win, a.fadc_win)
    share, share_src, n = shares(M, i0, i1)
    keep = R["srt"].astype(bool) if a.pulses == "srt" else np.ones(len(R["t"]), bool)
    hit_lines = write_hits(os.path.join(a.out, "npz"), R, share, E, keep, a.parts, a.min_pulses, "SRTInIcePulses" if a.pulses == "srt" else "InIcePulses")
    np.savez_compressed(os.path.join(a.out, "labels.npz"), rc_ev=R["ev"], rc_dom=R["dom"], rc_t=R["t"], rc_q=R["q"], rc_atwd=R["atwd"], rc_srt=R["srt"],
                        label=label, share=share.astype(np.float32), share_src=share_src, n_sig_in_window=n_sig.astype(np.int16),
                        n_pe_lepton=n["pe_lep"].astype(np.int32), n_pe_hadrons=n["pe_had"].astype(np.int32), n_pe_other=n["pe_oth"].astype(np.int32),
                        n_ap_lepton=n["ap_lep"].astype(np.int32), n_ap_hadrons=n["ap_had"].astype(np.int32),
                        mc_ev=M["ev"], mc_dom=M["dom"], mc_t=M["t"], mc_q=M["q"], mc_label=mc_label, mc_n_pe_window=n_pe_win.astype(np.int32),
                        mc_pe_lepton=M["pe_lep"], mc_pe_hadrons=M["pe_had"], mc_pe_other=M["pe_oth"], mc_ap_lepton=M["ap_lep"], mc_ap_hadrons=M["ap_had"],
                        label_codes=np.array(list(PULSE_SOURCES.values())), label_names=np.array(list(PULSE_SOURCES.keys())),
                        pe_win=a.pe_win, atwd_win=a.atwd_win, fadc_win=a.fadc_win)
    # ---- report
    q, s = R["q"], R["srt"].astype(bool); qm = M["q"]; mm = i1 > i0; sh = share[mm]; fin = np.isfinite(sh)
    npe_pulse = M["pe_lep"] + M["pe_had"] + M["pe_oth"]
    smp, cnt = np.unique(E["ev_sample"], return_counts=True)
    L = [f"# Reco-truth matching: {len(E['ev_run'])} events ({', '.join(f'{x} {c}' for x, c in zip(smp, cnt))})", "",
         f"Dumps {len(paths)} ({os.path.dirname(paths[0])}); {int(P['npe'].sum()):,} PE in {len(pkey):,} MCPE entries -> {len(mkey):,} MC pulses "
         f"(PMTResponseSimulator, merge window {float(parts[0]['merge_window']):g} ns) -> {len(R['t']):,} reco pulses ({str(parts[0]['reco_key'])}, "
         f"{pct(s):.1f} % in {str(parts[0]['srt_key'])}).  ",
         f"Windows: PE -> MC [{a.pe_win[0]:+g}, {a.pe_win[1]:+g}), MC -> reco ATWD [{a.atwd_win[0]:+g}, {a.atwd_win[1]:+g}), FADC "
         f"[{a.fadc_win[0]:+g}, {a.fadc_win[1]:+g}) ns.  Caveat: fresh PMT draw of the noise-free PEs; reco noise / production afterpulses -> unknown.", "",
         "## MC pulses", "", f"- PE per MC pulse: 1 PE {pct(npe_pulse == 1):.2f} %, > 1 PE {pct(npe_pulse > 1):.2f} % "
         f"({100 * qm[npe_pulse > 1].sum() / qm.sum():.1f} % of charge), afterpulse only {pct(npe_pulse == 0):.2f} %",
         "", "| step-1 label | % of MC pulses |", "|---|---|"] + [f"| {NAME[c]} | {pct(mc_label == c):.2f} |" for c in sorted(set(mc_label.tolist()))]
    L += ["", "## Reco pulses", "", "| label | all: % | all: % charge | SRT: % | ATWD: % | FADC: % |", "|---|---|---|---|---|---|"]
    for c in sorted(set(label.tolist())):
        m = label == c
        L.append(f"| {NAME[c]} | {pct(m):.2f} | {100 * q[m].sum() / q.sum():.2f} | {pct(m[s]):.2f} | {pct(m[R['atwd']]):.2f} | {pct(m[~R['atwd']]):.2f} |")
    L += ["", f"Lepton share N_PE(lepton) / (N_PE(lepton) + N_PE(hadrons)) of the {mm.sum():,} matched reco pulses (share from PEs "
          f"{(share_src == 0).sum():,}, afterpulse parents {(share_src == 1).sum():,}, cosmic only / NaN {(share_src == 2).sum():,}):", "",
          "| share | reco pulses | % of matched | % of matched charge |", "|---|---|---|---|"]
    qmm = q[mm]
    for nm, m in [("0", fin & (sh == 0)), ("(0, 0.5)", (sh > 0) & (sh < 0.5)), ("[0.5, 1)", (sh >= 0.5) & (sh < 1)), ("1", sh == 1), ("NaN", ~fin)]:
        L.append(f"| {nm} | {m.sum():,} | {pct(m):.2f} | {100 * qmm[m].sum() / qmm.sum():.2f} |")
    L += ["", f"Signal MC pulses inside a signal reco pulse's window: {pct(np.cumsum(np.bincount(i0[label == 0], minlength=len(mkey) + 1) - np.bincount(i1[label == 0], minlength=len(mkey) + 1))[:-1][mc_label == 0] > 0):.1f} %",
          "", "## MaskFormer hits files", ""] + hit_lines
    open(os.path.join(a.out, "report.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
