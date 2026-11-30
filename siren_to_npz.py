"""coinc_siren L2 files + the per-PE truth of the Det files -> the hits npz of the anti-kT / MaskFormer chain
(layout of oscnext/antikt/root_to_npz.py, sample 'coinc_siren'), with a per-pulse truth label:

  hit_parent  int8    0 = neutrino interaction (numu CC: muon + hadrons), 1 = coincident muon, 2 = noise / no MC PE matched
  hit_frac_mu float32 share of the MC photo-electrons behind the pulse that come from the coincident muon (NaN for 2)
  hit_npe_mc  float32 MC photo-electrons matched to the pulse (0 for 2)

Truth source (--truth phot, default): the PhotonSeriesMap of the Phot files, every photon that reached a DOM with the particle
that emitted it (times shifted by the TimeShift of the L2 frame).  --truth det uses instead the MCPESeriesMap +
MCPESeriesMapParticleIDMap of the Det files, which clsim made at Phot level with its own angular acceptance: the detector
response was simulated from a different photo-electron draw (I3MCPESeriesMap_0.99, deleted), so 30-40 % of the pulses find no
PE there.  Every particle is traced to its primary in the I3MCTree: the NuMu/NuMuBar primary -> 0, the 'unknown' primary that
carries the coincident muon -> 1.  Reco pulses are the
SRTInIcePulses (else SplitInIcePulses cleaned as data_to_npz.py does) of all InIceSplit P frames of the L2 Q frame (union,
as data_union of data_to_npz.py); a pulse is labelled by the MC PEs on its DOM within --window ns of its time, the window
cut at the midpoints to the neighbouring pulses of the DOM, by the majority of the photo-electron count.

  source icetray_env.sh; $ICETRAY_SHELL python siren_to_npz.py --chunk 0 [--max-events 30] [--out ../oscnext/antikt/npz_siren]

Event truth: E_vis_gev (= VisibleEnergy = E_nu), E_nu_gev, vertex (m), nu_dir (travel direction), E_mu_gev (coincident muon energy
at its closest approach to the detector centre from the MMCTrackList; else the continuous-loss estimate at the vertex),
E_mu0_gev (injection), E_mu_vertex_est_gev, mu_dir, mu_x0, impact_m (vertex to the muon line), t_first_ns (first pulse minus the
neutrino interaction time), n_splits, run, event_id, q_nu_mc, q_mu_mc (MC PEs per source in the event), SelectionRow, chunk.
"""
import argparse, os, sys, time, collections
import numpy as np
from icecube import icetray, dataio, dataclasses, simclasses

HERE = os.path.dirname(os.path.abspath(__file__))
ANTIKT = os.path.join(HERE, "..", "oscnext", "antikt")
A_LOSS, B_LOSS = 0.24, 3.3e-4           # GeV/m, 1/m (README)


def pid_key(pid):
    return (int(pid.majorID), int(pid.minorID))


def primary_class(tree):
    """{(major, minor): 0 neutrino / 1 coincident muon} for every particle of the tree, by its primary"""
    cls = {}
    prim = {}
    for p in tree.get_primaries():
        prim[pid_key(p.id)] = 1 if p.type == dataclasses.I3Particle.unknown else 0
    for p in tree:
        q = p; hops = 0
        while tree.has_parent(q) and hops < 10000:
            q = tree.parent(q); hops += 1
        cls[pid_key(p.id)] = prim.get(pid_key(q.id), 0)
    return cls


def event_key(fr):
    """events are matched between the levels by their SelectionRow (set at Gen; the Phot files have no I3EventHeader yet)"""
    return ("row", int(fr["SelectionRow"].value)) if "SelectionRow" in fr else ("id", int(fr["I3EventHeader"].event_id))


def mc_truth(det_file, max_events, level="phot"):
    """event_id -> {moduleID: (times [n], npe or photon weight [n], class [n])} from the Det (MCPE) or Phot (photon) file"""
    out = {}; t0 = time.time(); n = 0
    for fr in dataio.I3File(det_file):
        if fr.Stop != icetray.I3Frame.DAQ: continue
        eid = event_key(fr); cls = primary_class(fr["I3MCTree"])
        per_dom = {}
        if level == "phot":
            for om, series in fr["PhotonSeriesMap"].items():
                if om.om > 60 or om.string > 86: continue
                mid = 60 * (om.string - 1) + om.om - 1
                per_dom[mid] = (np.array([ph.time for ph in series]), np.array([ph.weight for ph in series], float),
                                np.array([cls.get((int(ph.particleMajorID), int(ph.particleMinorID)), 0) for ph in series], np.int8))
            out[eid] = per_dom; n += 1
            if max_events and n >= max_events: break
            continue
        pes = fr["MCPESeriesMap"]
        if "MCPESeriesMapParticleIDMap" in fr:
            idmap = fr["MCPESeriesMapParticleIDMap"]
            for om, series in pes.items():
                if om.om > 60 or om.string > 86: continue
                mid = 60 * (om.string - 1) + om.om - 1
                t = np.array([pe.time for pe in series]); q = np.array([pe.npe for pe in series], float); c = np.full(len(series), 2, np.int8)
                if om in idmap:
                    for pid, idx in idmap[om].items():
                        c[np.fromiter(idx, int)] = cls.get(pid_key(pid), 0)
                per_dom[mid] = (t, q, c)
        else:
            for om, series in pes.items():
                if om.om > 60 or om.string > 86: continue
                mid = 60 * (om.string - 1) + om.om - 1
                per_dom[mid] = (np.array([pe.time for pe in series]), np.array([pe.npe for pe in series], float),
                                np.array([cls.get(pid_key(pe.ID), 0) for pe in series], np.int8))
        out[eid] = per_dom; n += 1
        if max_events and n >= max_events: break
    print(f"truth of {n} events read from {os.path.basename(det_file)} in {time.time() - t0:.0f} s", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chunk", type=int, required=True); ap.add_argument("--out", default=os.path.join(ANTIKT, "npz_siren"))
    ap.add_argument("--l2", default=os.path.join(HERE, "out", "L2")); ap.add_argument("--det", default=os.path.join(HERE, "out", "Det"))
    ap.add_argument("--max-events", type=int, default=0); ap.add_argument("--window", type=float, default=30.0, help="ns, MC PE matching")
    ap.add_argument("--min-hits", type=int, default=3); ap.add_argument("--max-hits", type=int, default=4000)
    ap.add_argument("--truth", choices=["phot", "det"], default="phot"); ap.add_argument("--phot", default=os.path.join(HERE, "out", "Phot"))
    ap.add_argument("--max-truth", type=int, default=0, help="events of the truth file to read (tests)")
    ap.add_argument("--srt", nargs=3, type=float, default=(150.0, 1000.0, 3), help="fallback cleaning when SRTInIcePulses is absent")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    doms = np.load(os.path.join(ANTIKT, "npz_hits", "doms_xyz.npy")).astype(np.float64)
    truth = mc_truth(os.path.join(a.phot if a.truth == "phot" else a.det, f"chunk_{a.chunk:03d}.i3.zst"), a.max_truth, a.truth)
    R_m, T_ns, n_iter = a.srt; n_iter = int(n_iter)

    def srt_clean(rows):
        n = len(rows)
        if n == 0 or n_iter == 0: return np.ones(n, bool)
        mid = rows[:, 0].astype(np.int64); t = rows[:, 1]; hlc = rows[:, 3] > 0
        d = np.linalg.norm(doms[mid][:, None, :] - doms[mid][None, :, :], axis=2)
        near = (d <= R_m) & (np.abs(t[:, None] - t[None, :]) <= T_ns) & (mid[:, None] != mid[None, :])
        keep = hlc & ((near & hlc[None, :]).sum(1) >= 2)
        for _ in range(n_iter):
            new = keep | (near[:, keep].any(1) if keep.any() else False)
            if (new == keep).all(): break
            keep = new
        return keep

    stats = collections.Counter(); dts = []; pulse_key_used = collections.Counter()

    def pulses_of(fr):
        for key in ("SRTInIcePulses", "SplitInIcePulses", "InIcePulses"):
            if key in fr: break
        else:
            return None
        pm = dataclasses.I3RecoPulseSeriesMap.from_frame(fr, key); rows = []
        for om, ps in pm.items():
            if om.om > 60 or om.string > 86: continue
            mid = 60 * (om.string - 1) + om.om - 1
            for p in ps:
                rows.append((mid, p.time, p.charge, float(bool(p.flags & dataclasses.I3RecoPulse.PulseFlags.LC))))
        rows = np.array(rows, np.float64).reshape(-1, 4)
        if key != "SRTInIcePulses": rows = rows[srt_clean(rows)]
        pulse_key_used[key] += 1
        return rows[:, :3]

    def label(eid, rows, tshift):
        """hit_parent, frac_mu, npe_mc per pulse row (moduleID, t, q); tshift = what to ADD to the truth times"""
        par = np.full(len(rows), 2, np.int8); frac = np.full(len(rows), np.nan, np.float32); npe = np.zeros(len(rows), np.float32)
        per_dom = truth.get(eid, {})
        for mid in np.unique(rows[:, 0]).astype(int):
            sel = np.flatnonzero(rows[:, 0] == mid); t = rows[sel, 1]; o = np.argsort(t); sel, t = sel[o], t[o]
            if mid not in per_dom: continue
            mt, mq, mc = per_dom[mid]; mt = mt + tshift
            lo = np.maximum(t - a.window, np.concatenate([[-np.inf], 0.5 * (t[1:] + t[:-1])]))
            hi = np.minimum(t + a.window, np.concatenate([0.5 * (t[1:] + t[:-1]), [np.inf]]))
            for k, i in enumerate(sel):
                m = (mt >= lo[k]) & (mt < hi[k])
                if len(mt): dts.append(np.min(np.abs(mt - t[k])))
                if not m.any(): continue
                q_nu = mq[m & (mc == 0)].sum(); q_mu = mq[m & (mc == 1)].sum(); tot = mq[m].sum()
                par[i] = 1 if q_mu > q_nu else 0; frac[i] = q_mu / tot; npe[i] = tot
        return par, frac, npe

    events = []; t0 = time.time(); cur = None

    def flush(cur):
        if cur is None: return
        stats["q"] += 1
        with_p = [p for p in cur["splits"] if p is not None and len(p) >= a.min_hits]
        if not with_p: stats["no_pulses"] += 1; return
        allp = np.concatenate(with_p)
        if len(allp) > a.max_hits: stats["big"] += 1; return
        if len(allp) < a.min_hits: stats["small"] += 1; return
        cur["pulses"] = allp[np.argsort(allp[:, 1], kind="stable")]; cur["n_splits"] = len(cur["splits"]); del cur["splits"]
        events.append(cur); stats["kept"] += 1

    for fr in dataio.I3File(os.path.join(a.l2, f"chunk_{a.chunk:03d}.i3.zst")):
        if fr.Stop == icetray.I3Frame.DAQ:
            flush(cur); h = fr["I3EventHeader"]; key = event_key(fr)
            if key not in truth: cur = None; stats["q_no_truth"] += 1; continue
            tree = fr["I3MCTree"]; nu = [p for p in tree.get_primaries() if p.type != dataclasses.I3Particle.unknown][0]
            lep = [d for d in tree.get_daughters(nu)]; vtx = lep[0].pos if lep else nu.pos
            cm = fr["CoincMuon"]; info = fr["CoincMuonInfo"]
            mu_dir = np.array([cm.dir.x, cm.dir.y, cm.dir.z]); mu_x0 = np.array([cm.pos.x, cm.pos.y, cm.pos.z]); v = np.array([vtx.x, vtx.y, vtx.z])
            s_v = float(np.dot(v - mu_x0, mu_dir)); impact = float(np.linalg.norm(v - mu_x0 - s_v * mu_dir))
            E0 = float(info["mu_E0"]); E_est = (E0 + A_LOSS / B_LOSS) * np.exp(-B_LOSS * max(s_v, 0)) - A_LOSS / B_LOSS
            Ec = np.nan
            if "MMCTrackList" in fr:
                for tr in fr["MMCTrackList"]:
                    if pid_key(tr.particle.id) == pid_key(cm.id) or (tr.particle.type in (dataclasses.I3Particle.MuMinus, dataclasses.I3Particle.MuPlus) and abs(tr.particle.energy - E0) < 1e-6):
                        Ec = float(tr.Ec) if tr.Ec > 0 else np.nan
            cur = dict(run=h.run_id, event_id=h.event_id, key=key, splits=[], nu_time=float(nu.time), E_vis=float(fr["VisibleEnergy"].value),
                       E_nu=float(nu.energy), vertex=v, nu_dir=np.array([nu.dir.x, nu.dir.y, nu.dir.z]), mu_dir=mu_dir, mu_x0=mu_x0,
                       E_mu0=E0, E_mu_est=float(E_est), E_mu_c=Ec, impact=impact, sel_row=int(fr["SelectionRow"].value) if "SelectionRow" in fr else -1,
                       pdg=int(nu.pdg_encoding), tshift=-float(fr["TimeShift"].value) if (a.truth == "phot" and "TimeShift" in fr) else 0.0)
            if a.max_events and stats["kept"] >= a.max_events: cur = None; break
        elif fr.Stop == icetray.I3Frame.Physics and cur is not None:
            h = fr["I3EventHeader"]
            if h.sub_event_stream != "InIceSplit": continue
            if stats["p"] == 0: print("P keys:", sorted(k for k in fr.keys() if "Pulses" in k), flush=True)
            stats["p"] += 1; cur["splits"].append(pulses_of(fr))
    flush(cur)
    print(f"chunk {a.chunk}: {dict(stats)}, pulse maps {dict(pulse_key_used)}, {time.time() - t0:.0f} s", flush=True)
    if not events: raise SystemExit("no events")
    hits, dom, par, frac, npe, off, tfirst = [], [], [], [], [], [0], []
    for e in events:
        p = e["pulses"]; mid = p[:, 0].astype(np.int64); t = p[:, 1] - p[0, 1]
        pa, fr_, np_ = label(e["key"], p, e["tshift"])
        hits.append(np.column_stack([doms[mid], t, p[:, 2]]).astype(np.float32)); dom.append(mid.astype(np.int16))
        par.append(pa); frac.append(fr_); npe.append(np_); off.append(off[-1] + len(p)); tfirst.append(p[0, 1] - e["nu_time"])
        e["q_nu_mc"] = sum(q[c == 0].sum() for _, q, c in truth[e["key"]].values()); e["q_mu_mc"] = sum(q[c == 1].sum() for _, q, c in truth[e["key"]].values())
    par = np.concatenate(par); dts = np.array(dts)
    N = len(events); col = lambda k, dt: np.array([e[k] for e in events], dt)
    E_mu = np.where(np.isfinite(col("E_mu_c", float)), col("E_mu_c", float), col("E_mu_est", float))
    out = os.path.join(a.out, f"coinc_siren_part_{a.chunk:04d}.npz")
    np.savez_compressed(out, hits=np.concatenate(hits), hit_dom=np.concatenate(dom), hit_parent=par, hit_frac_mu=np.concatenate(frac),
                        hit_npe_mc=np.concatenate(npe), offsets=np.array(off, np.int64), sample="coinc_siren", truth_class=np.zeros(N, np.int8),
                        t_first_ns=np.array(tfirst, np.float64), E_vis_gev=col("E_vis", np.float64), E_nu_gev=col("E_nu", np.float64),
                        vertex=np.stack([e["vertex"] for e in events]), nu_dir=np.stack([e["nu_dir"] for e in events]),
                        n_pulses=np.diff(off).astype(np.int32), n_doms=np.array([len(np.unique(d)) for d in dom], np.int32),
                        src_part=np.full(N, a.chunk, np.int32), src_eventID=col("event_id", np.int32),
                        E_mu_gev=E_mu, E_mu0_gev=col("E_mu0", np.float64), E_mu_vertex_est_gev=col("E_mu_est", np.float64), E_mu_centre_gev=col("E_mu_c", np.float64),
                        mu_dir=np.stack([e["mu_dir"] for e in events]), mu_x0=np.stack([e["mu_x0"] for e in events]), impact_m=col("impact", np.float64),
                        t_shift_ns=np.full(N, np.nan), n_splits=col("n_splits", np.int32), run=col("run", np.int64), event_id=col("event_id", np.int64),
                        q_nu_mc=col("q_nu_mc", np.float64), q_mu_mc=col("q_mu_mc", np.float64), selection_row=col("sel_row", np.int64), pdg=col("pdg", np.int32),
                        chunk=a.chunk, window_ns=a.window, truth_level=a.truth)
    q = np.concatenate(hits)[:, 4]
    big = q >= 2.0
    print(f"unmatched among pulses >= 2 PE: {100 * np.mean(par[big] == 2):.1f} % of {big.sum()}; truth {a.truth}, first event tshift {events[0]['tshift']:.0f} ns", flush=True)
    print(f"wrote {out}: {N} events, {off[-1]} pulses; hit_parent counts nu {np.sum(par == 0)}, mu {np.sum(par == 1)}, unmatched {np.sum(par == 2)} "
          f"({100 * np.mean(par == 2):.1f} % of pulses, {100 * q[par == 2].sum() / q.sum():.1f} % of charge); "
          f"|dt| reco pulse to nearest MC PE on the DOM: median {np.median(dts):.1f} ns, within 10/30/100 ns {[round(100 * np.mean(dts <= w), 1) for w in (10, 30, 100)]} %; "
          f"events with >= 1 muon pulse {100 * np.mean([np.any(par[off[i]:off[i + 1]] == 1) for i in range(N)]):.1f} %, with >= 1 neutrino pulse "
          f"{100 * np.mean([np.any(par[off[i]:off[i + 1]] == 0) for i in range(N)]):.1f} %; E_mu from MMC centre for {np.isfinite(col('E_mu_c', float)).sum()} events", flush=True)


if __name__ == "__main__":
    main()
