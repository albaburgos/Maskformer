"""WhaT reco-truth step 1 (icetray): LeptonInjector Level2 files -> PMT simulation -> flat per-pulse dumps for match_what.py.

  $ICETRAY_SHELL python extract_what.py --list lists_l2/li_22703_CC.txt --first 0 --n 1 --out dump/li_22703_CC_000.npz

The counterpart of maskformer/recotruth/extract.py (whose helpers it uses) for LeptonInjector files, with one event per split.
--list holds lines "<Level2 i3 file> <m1 parquet or ->".
  Events       InIceSplit P frames, keyed (run_id, event_id, sub_event_id).  With an m1 parquet of the WhaT stage-3 selection: only
               the splits listed there, with the selection's truth morphology and event_class.  With "-": every split with at
               least --min-srt-doms SRT DOMs (the Level2 sample; morphology -2).
  Reco pulses  SRTInIcePulses of the P frame, digitizer flag (ATWD if width < 6 ns).
  MCPEs        the noise-free PEs of the Q frame, shared by its splits, with their truth object from the ParticleIDMap: 0 lepton,
               1 hadrons (as extract.py), 2 other = anything under a non-neutrino primary or in BackgroundI3MCTree (the cosmic-ray
               overlay).  PEs without a particle id, or whose particle is in no tree, count as other (n_unknown_pid).
  MC pulses    as extract.py.
  Event truth  interacting neutrino, energy and direction of the lepton and of the hadrons, vertex; energy and direction of the
               most energetic 'other' muon.
"""
import argparse, os, sys, time
import numpy as np
from icecube import icetray, dataio, dataclasses, phys_services       # dataio: I3Reader
from icecube.icetray import I3Tray
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "maskformer", "recotruth"))
from extract import (P, HADRONS, OTHER, SRC_NAMES, GCD, PE_KEYS, MC_KEYS, pid_key, dom_id, in_ice, direction, source_class,   # noqa: E402
                     interacting_neutrino, final_state, truth_objects, add_pes, add_mc_pulses)

MUONS = (P.MuMinus, P.MuPlus)


def other_muon(tree, cls, bkg=None):
    """most energetic muon of the 'other' light"""
    best = None
    for t in ([tree] + ([bkg] if bkg is not None else [])):
        for p in t:
            if p.type in MUONS and cls.get(pid_key(p.id), OTHER) == OTHER and np.isfinite(p.energy) and (best is None or p.energy > best.energy): best = p
    return best


def m1_events(path):
    """(run, event) -> {sub_event_id: (morphology, event_class)} of the stage-3 events in an m1 parquet"""
    import pyarrow.parquet as pq
    t = pq.read_table(path, columns=["I3EventHeader", "morphology", "event_class"]).to_pydict(); out = {}
    for h, m, c in zip(t["I3EventHeader"], t["morphology"], t["event_class"]):
        out.setdefault((int(h["run_id"]), int(h["event_id"])), {})[int(h["sub_event_id"])] = (int(m), int(c))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", required=True); ap.add_argument("--first", type=int, default=0); ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--out", required=True); ap.add_argument("--gcd", default=GCD); ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--srt", default="SRTInIcePulses"); ap.add_argument("--min-srt-doms", type=int, default=8, help="splits kept without an m1 list")
    ap.add_argument("--max-events", type=int, default=0); ap.add_argument("--merge-window", type=float, default=0.2)
    a = ap.parse_args(); os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    rows = [l.split() for l in open(a.list) if l.strip()][a.first:a.first + a.n]
    pe = {k: [] for k in PE_KEYS}; mc = {k: [] for k in MC_KEYS}
    rc = {k: [] for k in ["ev", "split", "dom", "t", "q", "width", "atwd"]}
    QK = ["q_run", "q_event", "nu_pdg", "interaction", "E_nu_gev", "E_lep_gev", "lep_dir", "lep_type", "E_had_gev", "had_dir", "vertex",
          "nu_dir", "E_oth_gev", "oth_dir", "has_idmap", "n_unknown_pid"]
    SK = ["s_q", "s_sub", "morphology", "event_class"]
    qv = {k: [] for k in QK}; sv = {k: [] for k in SK}
    st = dict(t0=time.time(), cur=None)                                # cur: the selected Q frame the following P frames belong to

    files = [r[0] for r in rows]; m1 = [r[1] if len(r) > 1 and r[1] != "-" else None for r in rows]
    wants = [m1_events(p) if p else None for p in m1]
    n_m1 = sum(sum(len(v) for v in w.values()) for w in wants if w is not None)
    want = None                                                        # (run, event) -> splits, merged over the m1 files (run ids differ per file)
    if any(w is not None for w in wants):
        want = {}
        for w in wants:
            for k, v in (w or {}).items():
                if k in want: raise SystemExit(f"duplicate (run, event) {k} across the m1 files of this block")
                want[k] = v

    def select(fr):
        st["cur"] = None
        if "I3EventHeader" not in fr or "I3MCPESeriesMapWithoutNoise" not in fr: return False
        h = fr["I3EventHeader"]; subs = None
        if want is not None:
            subs = want.get((int(h.run_id), int(h.event_id)))
            if not subs: return False
        if a.max_events and len(sv["s_q"]) >= a.max_events: return False
        tk = "I3MCTree" if "I3MCTree" in fr else "I3MCTree_preMuonProp" if "I3MCTree_preMuonProp" in fr else None
        if tk is None: return False
        tree = fr[tk]; bkg = fr["BackgroundI3MCTree"] if "BackgroundI3MCTree" in fr else None
        cls = source_class(tree, bkg); nu = interacting_neutrino(tree)
        v, lep, hads, had = final_state(tree, nu) if nu is not None else (None, None, [], None)
        it = 0 if nu is None else 1 if lep is not None else 2          # no neutrino / CC / NC
        om_ = other_muon(tree, cls, bkg); u = direction
        nan3 = np.full(3, np.nan)
        vals = [int(h.run_id), int(h.event_id), int(nu.pdg_encoding) if nu else 0, it, float(nu.energy) if nu else np.nan,
                float(lep.energy) if lep else np.nan, u(lep) if lep else (u(nu) if nu else nan3), int(lep.pdg_encoding) if lep else 0,
                float(sum(x.energy for x in hads)) if hads else np.nan, u(had) if had else (u(nu) if nu else nan3),
                np.array([v.x, v.y, v.z]) if v is not None else nan3, u(nu) if nu else nan3,
                float(om_.energy) if om_ else np.nan, u(om_) if om_ else nan3, "I3MCPESeriesMapParticleIDMap" in fr, 0]
        for k, x in zip(QK, vals): qv[k].append(x)
        st["cur"] = dict(q=len(qv["q_run"]) - 1, subs=subs, cls=cls, run=int(h.run_id), event=int(h.event_id))
        fr["I3MCPESeriesMap"] = fr["I3MCPESeriesMapWithoutNoise"]      # PMTResponseSimulator reads <Input> + <Input>ParticleIDMap
        return True

    def dump(fr):
        c = st["cur"]; e = c["q"]; cls = c["cls"]; unknown = 0
        pidm = fr["I3MCPESeriesMapParticleIDMap"] if "I3MCPESeriesMapParticleIDMap" in fr else None
        idm = fr["I3MCPulseSeriesMapUnmergedParticleIDMap"] if "I3MCPulseSeriesMapUnmergedParticleIDMap" in fr else None
        for om, ser in fr["I3MCPESeriesMap"].items():
            if not in_ice(om) or len(ser) == 0: continue
            ob, n = truth_objects(pidm, om, len(ser), cls, OTHER); unknown += n; add_pes(pe, e, om, ser, ob)
        for om, ps in fr["I3MCPulseSeriesMapUnmerged"].items():
            if not in_ice(om) or len(ps) == 0: continue
            if idm is not None: ob, n = truth_objects(idm, om, len(ps), cls, OTHER); unknown += n
            else: ob = np.full(len(ps), OTHER if pidm is None else HADRONS, np.int8)      # no particle ids for the pulses
            add_mc_pulses(mc, e, om, ps, ob, a.merge_window)
        qv["n_unknown_pid"][e] = unknown
        if e % 200 == 0: print(f"Q frame {e} : {len(sv['s_q'])} splits, {time.time() - st['t0']:.0f} s", flush=True)
        return True

    def split(fr):
        c = st["cur"]
        if c is None or a.srt not in fr: return False
        h = fr["I3EventHeader"]
        if h.sub_event_stream != "InIceSplit" or int(h.run_id) != c["run"] or int(h.event_id) != c["event"]: return False
        sub = int(h.sub_event_id); morph, ecls = (-2, -2)
        if c["subs"] is not None:
            if sub not in c["subs"]: return False
            morph, ecls = c["subs"][sub]
        rp = dataclasses.I3RecoPulseSeriesMap.from_frame(fr, a.srt)
        if c["subs"] is None and sum(1 for om, ps in rp.items() if len(ps)) < a.min_srt_doms: return False
        s = len(sv["s_q"])
        for om, ps in rp.items():
            if not in_ice(om) or len(ps) == 0: continue
            n = len(ps); wd = np.array([p.width for p in ps])
            rc["ev"].append(np.full(n, c["q"])); rc["split"].append(np.full(n, s)); rc["dom"].append(np.full(n, dom_id(om)))
            rc["t"].append(np.array([p.time for p in ps])); rc["q"].append(np.array([p.charge for p in ps])); rc["width"].append(wd); rc["atwd"].append(wd < 6.0)
        for k, x in zip(SK, [c["q"], sub, morph, ecls]): sv[k].append(x)
        return False

    tray = I3Tray()
    tray.Add("I3Reader", FilenameList=[a.gcd] + files)
    tray.context["I3RandomService"] = phys_services.I3GSLRandomService(a.seed)
    tray.Add(select, Streams=[icetray.I3Frame.DAQ])
    tray.Add("PMTResponseSimulator", "pmt", Input="I3MCPESeriesMap", Output="I3MCPulseSeriesMapUnmerged", MergeHits=False, RandomServiceName="I3RandomService")
    tray.Add(dump, Streams=[icetray.I3Frame.DAQ])
    tray.Add(split, Streams=[icetray.I3Frame.Physics])
    tray.Execute(); tray.Finish()

    cat = lambda d: {k: np.concatenate(v) if v else np.zeros(0) for k, v in d.items()}
    out = {f"pe_{k}": v for k, v in cat(pe).items()}; out.update({f"mc_{k}": v for k, v in cat(mc).items()}); out.update({f"rc_{k}": v for k, v in cat(rc).items()})
    out.update({k: np.array(v) for k, v in qv.items()}); out.update({k: np.array(v) for k, v in sv.items()})
    np.savez_compressed(a.out, **out, src_names=np.array(SRC_NAMES), files=np.array(files), m1=np.array([p or "-" for p in m1]), srt_key=a.srt,
                        seed=a.seed, merge_window=a.merge_window, n_m1_events=n_m1)
    print(f"wrote {a.out}: {len(files)} files, {len(qv['q_run'])} Q frames, {len(sv['s_q'])} splits (m1 lists {n_m1}), {len(out['pe_t'])} MCPE entries, "
          f"{len(out['mc_t'])} MC pulses, {len(out['rc_t'])} SRT pulses, unknown-pid PEs {int(np.sum(qv['n_unknown_pid']))}, {time.time() - st['t0']:.0f} s", flush=True)


if __name__ == "__main__":
    main()
