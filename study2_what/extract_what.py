"""WhaT reco-truth stage 1 (icetray): the stage-3 events of Alex Wen's WhaT selection (v7 m1 parquet) in their Level2 i3 files ->
PMTResponseSimulator -> flat per-pulse dumps for match_what.py.  Variant of ../common/recotruth/extract.py (unchanged) for
LeptonInjector + MuonGun files and per-split events.

Events  = InIceSplit P frames, keyed (run_id, event_id, sub_event_id) as WhaT stage 0 (one event per split).  With an m1 parquet only the
          splits listed there (= events passing the stage-3 cut, with Alex's truth `morphology`); without one (MuonGun lists, "-") every
          InIceSplit split with >= --min-srt-doms SRT DOMs.
Reco    = SRTInIcePulses of that P frame (the pulses the stage-3 parquet holds; width -> ATWD flag as meows).
Truth   = the Q frame's noise-free PEs (I3MCPESeriesMapWithoutNoise), shared by its splits; object per PE from the MCPE ParticleIDMap:
          0 lepton (charged lepton of the neutrino interaction + descendants), 1 hadrons (rest of the neutrino tree), 2 other (anything
          under a non-neutrino primary or in BackgroundI3MCTree: cosmic-ray overlay, the MuonGun muon).  Files without an ID map
          (MuonGun) -> every PE 'other'.  IDs not found in any tree -> 'other' (counted).
MC pulses: PMTResponseSimulator MergeHits=False, merged in python (timeMergeHits 0.2 ns) keeping exact PE / afterpulse counts per object.
Event truth: interacting neutrino (LI: primary with a non-neutrino daughter), lepton / hadrons energy + direction, vertex; brightest
'other' muon (most energetic MuMinus/MuPlus under a non-neutrino primary) energy + direction; m1 morphology / event_class (-2 = no m1).

  $ICETRAY_SHELL python extract_what.py --list lists/li_22703_CC.txt --first 0 --n 5 --out dump/li_22703_CC_000.npz
"""
import argparse, os, time
import numpy as np
from icecube import icetray, dataio, dataclasses, simclasses, phys_services
from icecube.icetray import I3Tray
icetray.load("DOMLauncher", False)

LEPTON, HADRONS, OTHER = 0, 1, 2
P = dataclasses.I3Particle
LEPTON_TYPES = (P.EMinus, P.EPlus, P.MuMinus, P.MuPlus, P.TauMinus, P.TauPlus)
MUONS = (P.MuMinus, P.MuPlus)
SRC_NAMES = ["pe", "afterpulse", "early_afterpulse", "prepulse", "elastic_latepulse", "inelastic_latepulse"]
GCD = "/cvmfs/icecube.opensciencegrid.org/data/GCD/GeoCalibDetectorStatus_2020.Run134142.Pass2_V0.i3.gz"


def pid_key(pid): return (int(pid.majorID), int(pid.minorID))
def dom_id(om): return 60 * (om.string - 1) + om.om - 1
def in_ice(om): return om.om <= 60 and om.string <= 86
def u(p): return np.array([p.dir.x, p.dir.y, p.dir.z])


def source_class(tree, bkg=None):
    cls = {}; prim = {pid_key(p.id): p for p in tree.get_primaries()}
    for p in tree:
        chain = [p]
        while tree.has_parent(chain[-1]) and len(chain) < 10000: chain.append(tree.parent(chain[-1]))
        top = prim.get(pid_key(chain[-1].id))
        if top is None or not top.is_neutrino: cls[pid_key(p.id)] = OTHER
        elif len(chain) >= 2 and chain[-2].type in LEPTON_TYPES: cls[pid_key(p.id)] = LEPTON
        else: cls[pid_key(p.id)] = HADRONS
    if bkg is not None:
        for p in bkg: cls.setdefault(pid_key(p.id), OTHER)
    return cls


def interacting_neutrino(tree):
    best = None
    for p in tree:
        if not p.is_neutrino or not any(not x.is_neutrino for x in tree.get_daughters(p)): continue
        q = p
        while tree.has_parent(q): q = tree.parent(q)
        if q.is_neutrino and (best is None or p.energy > best.energy): best = p
    return best


def other_muon(tree, cls, bkg=None):
    best = None
    for t in ([tree] + ([bkg] if bkg is not None else [])):
        for p in t:
            if p.type in MUONS and cls.get(pid_key(p.id), OTHER) == OTHER and np.isfinite(p.energy) and (best is None or p.energy > best.energy): best = p
    return best


def time_merge(t, window=0.2):
    n = len(t); g = np.empty(n, np.int64); i = k = 0
    while i < n:
        j = i + 1
        while j < n and t[j] - t[i] <= window: j += 1
        g[i:j] = k; k += 1; i = j
    return g, k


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
    ap.add_argument("--max-events", type=int, default=0)
    ap.add_argument("--keep-prob", type=float, default=1.0, help="keep a Q frame with this probability (seeded; MuonGun volume)"); ap.add_argument("--merge-window", type=float, default=0.2)
    a = ap.parse_args(); os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    rows = [l.split() for l in open(a.list) if l.strip()][a.first:a.first + a.n]
    S = simclasses.I3MCPulse.I3MCPulseSource
    SRC = {int(S.PE): 0, int(S.AFTER_PULSE): 1, int(S.EARLY_AFTER_PULSE): 2, int(S.PRE_PULSE): 3, int(S.ELASTIC_LATE_PULSE): 4, int(S.INELASTIC_LATE_PULSE): 5}
    pe = {k: [] for k in ["ev", "dom", "t", "npe", "obj"]}
    mc = {k: [] for k in ["ev", "dom", "t", "q", "src", "pe_lep", "pe_had", "pe_oth", "ap_lep", "ap_had", "ap_oth"]}
    rc = {k: [] for k in ["ev", "split", "dom", "t", "q", "width", "atwd"]}
    QK = ["q_file", "q_run", "q_event", "nu_pdg", "interaction", "E_nu_gev", "E_lep_gev", "lep_dir", "lep_type", "E_had_gev", "had_dir", "vertex",
          "nu_dir", "E_oth_gev", "oth_dir", "has_idmap", "n_unknown_pid"]
    SK = ["s_q", "s_sub", "morphology", "event_class"]
    qv = {k: [] for k in QK}; sv = {k: [] for k in SK}
    rng = np.random.default_rng(a.seed)
    st = dict(t0=time.time(), file=-1, want=None, cur=None, nf=0, nonsel=0)

    files = [r[0] for r in rows]; m1 = [r[1] if len(r) > 1 and r[1] != "-" else None for r in rows]
    wants = [m1_events(p) if p else None for p in m1]
    n_m1 = sum(sum(len(v) for v in w.values()) for w in wants if w is not None)

    want = None                                                        # merged (run, event) -> splits over all m1 files (run ids differ per file)
    if any(w is not None for w in wants):
        want = {}
        for w in wants:
            for k, v in (w or {}).items():
                if k in want: raise SystemExit(f"duplicate (run, event) {k} across the m1 files of this block")
                want[k] = v

    def select(fr):
        if "I3EventHeader" not in fr or "I3MCPESeriesMapWithoutNoise" not in fr: return False
        h = fr["I3EventHeader"]; fi = -1
        if want is not None:
            subs = want.get((int(h.run_id), int(h.event_id)))
            if not subs: st["cur"] = None; st["nonsel"] += 1; return False
        else:
            subs = None
        if a.max_events and len(sv["s_q"]) >= a.max_events: st["cur"] = None; return False
        if a.keep_prob < 1.0 and rng.random() >= a.keep_prob: st["cur"] = None; return False
        tk = "I3MCTree" if "I3MCTree" in fr else "I3MCTree_preMuonProp" if "I3MCTree_preMuonProp" in fr else None
        if tk is None: st["cur"] = None; st["notree"] = st.get("notree", 0) + 1; return False
        tree = fr[tk]; bkg = fr["BackgroundI3MCTree"] if "BackgroundI3MCTree" in fr else None
        cls = source_class(tree, bkg); nu = interacting_neutrino(tree)
        lep = had = None; hads = []
        if nu is not None:
            d = tree.get_daughters(nu); v = d[0].pos if d else nu.pos
            leps = [x for x in d if x.type in LEPTON_TYPES]; hads = [x for x in d if x.type not in LEPTON_TYPES and not x.is_neutrino]
            lep = leps[0] if leps else None; had = max(hads, key=lambda x: x.energy) if hads else None
            it = 1 if lep is not None else 2
        else:
            v = None; it = 0
        om_ = other_muon(tree, cls, bkg)
        nan3 = np.full(3, np.nan)
        vals = [fi, int(h.run_id), int(h.event_id), int(nu.pdg_encoding) if nu else 0, it, float(nu.energy) if nu else np.nan,
                float(lep.energy) if lep else np.nan, u(lep) if lep else (u(nu) if nu else nan3), int(lep.pdg_encoding) if lep else 0,
                float(sum(x.energy for x in hads)) if hads else np.nan, u(had) if had else (u(nu) if nu else nan3),
                np.array([v.x, v.y, v.z]) if v is not None else nan3, u(nu) if nu else nan3,
                float(om_.energy) if om_ else np.nan, u(om_) if om_ else nan3, "I3MCPESeriesMapParticleIDMap" in fr, 0]
        for k, x in zip(QK, vals): qv[k].append(x)
        st["cur"] = dict(q=len(qv["q_run"]) - 1, subs=subs, cls=cls, run=int(h.run_id), event=int(h.event_id), used=False)
        fr["I3MCPESeriesMap"] = fr["I3MCPESeriesMapWithoutNoise"]
        return True

    def dump(fr):
        c = st["cur"]; e = c["q"]; cls = c["cls"]; unk = [0]
        def obj(idm, om, n):
            ob = np.full(n, OTHER, np.int8)
            if idm is not None and om in idm:
                for pid, idx in idm[om].items():
                    k = pid_key(pid); cl = cls.get(k)
                    if cl is None: unk[0] += len(idx); cl = OTHER
                    ob[np.fromiter(idx, int)] = cl
            return ob
        pes = fr["I3MCPESeriesMap"]; pidm = fr["I3MCPESeriesMapParticleIDMap"] if "I3MCPESeriesMapParticleIDMap" in fr else None
        for om, ser in pes.items():
            if not in_ice(om) or len(ser) == 0: continue
            n = len(ser)
            pe["ev"].append(np.full(n, e)); pe["dom"].append(np.full(n, dom_id(om))); pe["t"].append(np.array([p.time for p in ser]))
            pe["npe"].append(np.array([p.npe for p in ser], np.int32)); pe["obj"].append(obj(pidm, om, n))
        pm = fr["I3MCPulseSeriesMapUnmerged"]; idm = fr["I3MCPulseSeriesMapUnmergedParticleIDMap"] if "I3MCPulseSeriesMapUnmergedParticleIDMap" in fr else None
        for om, ps in pm.items():
            if not in_ice(om) or len(ps) == 0: continue
            n = len(ps); ob = obj(idm, om, n) if idm is not None else np.full(n, OTHER if pidm is None else HADRONS, np.int8)
            t = np.array([p.time for p in ps]); q = np.array([p.charge for p in ps]); src = np.array([SRC.get(int(p.source), -1) for p in ps])
            o = np.argsort(t, kind="stable"); t, q, src, ob = t[o], q[o], src[o], ob[o]
            g, k = time_merge(t, a.merge_window); first = np.r_[0, np.flatnonzero(np.diff(g)) + 1]
            qg = np.bincount(g, q, k); tg = np.where(qg > 0, np.bincount(g, q * t, k) / np.where(qg > 0, qg, 1), t[first])
            is_ap = (src == 1) | (src == 2)
            mc["ev"].append(np.full(k, e)); mc["dom"].append(np.full(k, dom_id(om))); mc["t"].append(tg); mc["q"].append(qg); mc["src"].append(src[first])
            for nm, cc in (("lep", LEPTON), ("had", HADRONS), ("oth", OTHER)):
                mc["pe_" + nm].append(np.bincount(g, (~is_ap & (ob == cc)).astype(float), k).astype(np.int32))
                mc["ap_" + nm].append(np.bincount(g, (is_ap & (ob == cc)).astype(float), k).astype(np.int32))
        qv["n_unknown_pid"][e] = unk[0]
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
