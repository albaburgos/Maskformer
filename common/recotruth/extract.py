"""Reco-truth stage 1 (icetray): neutrino events of the NuGen / SnowStorm L2 sets with per-PE particle ids
(I3MCPESeriesMapWithoutNoise + I3MCPESeriesMapParticleIDMap) -> PMTResponseSimulator -> flat per-pulse dumps for match.py.

Per selected Q frame:
  MCPEs        the noise-free PEs with their truth object from the MCPE ParticleIDMap: 0 lepton (the charged lepton of the
               interaction and everything it makes = the track for numu CC), 1 hadrons (the hadronic cascade), 2 other (light of
               coincident cosmic-ray showers, PolyplopiaPrimary).
  MC pulses    PMTResponseSimulator (DOMLauncher, default PMT settings: jitter, SPE charge, pre / late / after-pulses, saturation)
               with MergeHits=False, so every pulse has exactly one parent in its ParticleIDMap; then merged here with the
               simulator's own rule (MCHitMerging::timeMergeHits: hits within 0.2 ns of a group's first hit, charge summed, time
               charge-weighted, source = first hit's).  Each merged pulse keeps exact counts pe_* (photo-electron hits: PE, prepulse,
               late pulse) and ap_* (afterpulses, by parent object).  Verified: identical pulse count to MergeHits=True.
  reco pulses  --reco (InIcePulses) on the Q frame, digitizer flag (ATWD if width < 6 ns, meows parse_pulse_flags) and membership in
               --srt (SRTInIcePulses) of the first InIceSplit P frame.
  event truth  interacting neutrino, lepton / hadrons energy and direction, vertex, ... (as antikt_flavor_physics/flavor_to_npz_3ns.py)

The noise PEs and the production MC pulses are not stored at L2: these MC pulses are a fresh PMT draw of the true signal PEs, so reco
noise and production afterpulses have no MC counterpart (match.py labels them unknown).
Selection: --flavours (numu,nue,nutau), --interactions (cc,nc), --emin <= E_nu < --emax, down-going, vertex region (--region
deepcore_shell: r < 200 m around (50, -50), -550 < z < -100; or none).

  $ICETRAY_SHELL python extract.py --files files_numu.txt --first 0 --n 10 --flavours numu --interactions cc --out dump/part_000.npz
"""
import argparse, os, time
import numpy as np
from icecube import icetray, dataio, dataclasses, simclasses, phys_services
from icecube.icetray import I3Tray
icetray.load("DOMLauncher", False)

LEPTON, HADRONS, OTHER = 0, 1, 2
P = dataclasses.I3Particle
LEPTON_TYPES = (P.EMinus, P.EPlus, P.MuMinus, P.MuPlus, P.TauMinus, P.TauPlus)
FLAVOUR = {12: "nue", 14: "numu", 16: "nutau"}; CLASS = {"nue_lh": 0, "numu_lh": 1, "nutau_lh": 2, "nc_lh": 3}
SRC_NAMES = ["pe", "afterpulse", "early_afterpulse", "prepulse", "elastic_latepulse", "inelastic_latepulse"]
GCD = "/cvmfs/icecube.opensciencegrid.org/data/GCD/GeoCalibDetectorStatus_2020.Run134142.Pass2_V0.i3.gz"


def pid_key(pid): return (int(pid.majorID), int(pid.minorID))
def dom_id(om): return 60 * (om.string - 1) + om.om - 1
def in_ice(om): return om.om <= 60 and om.string <= 86


def source_class(tree):
    """particle id -> LEPTON (charged-lepton daughter of a neutrino primary's interaction + descendants), HADRONS (rest of that tree),
    OTHER (anything under a non-neutrino primary: coincident cosmic-ray showers)"""
    cls = {}; prim = {pid_key(p.id): p for p in tree.get_primaries()}
    for p in tree:
        chain = [p]
        while tree.has_parent(chain[-1]) and len(chain) < 10000: chain.append(tree.parent(chain[-1]))
        top = prim.get(pid_key(chain[-1].id))
        if top is None or not top.is_neutrino: cls[pid_key(p.id)] = OTHER
        elif len(chain) >= 2 and chain[-2].type in LEPTON_TYPES: cls[pid_key(p.id)] = LEPTON
        else: cls[pid_key(p.id)] = HADRONS
    return cls


def interacting_neutrino(tree):
    """most energetic neutrino under a neutrino primary that has a non-neutrino daughter (the NuGen interaction)"""
    best = None
    for p in tree:
        if not p.is_neutrino or not any(not x.is_neutrino for x in tree.get_daughters(p)): continue
        q = p
        while tree.has_parent(q): q = tree.parent(q)
        if q.is_neutrino and (best is None or p.energy > best.energy): best = p
    return best


def time_merge(t, q, window=0.2):
    """MCHitMerging::timeMergeHits on time-sorted hits: group index per hit, number of groups"""
    n = len(t); g = np.empty(n, np.int64); i = k = 0
    while i < n:
        j = i + 1
        while j < n and t[j] - t[i] <= window: j += 1
        g[i:j] = k; k += 1; i = j
    return g, k


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--files", required=True); ap.add_argument("--first", type=int, default=0); ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--out", required=True); ap.add_argument("--gcd", default=GCD); ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--flavours", default="numu"); ap.add_argument("--interactions", default="cc")
    ap.add_argument("--emin", type=float, default=150.0); ap.add_argument("--emax", type=float, default=1e4)
    ap.add_argument("--region", choices=["deepcore_shell", "none"], default="deepcore_shell"); ap.add_argument("--all-directions", action="store_true")
    ap.add_argument("--reco", default="InIcePulses"); ap.add_argument("--srt", default="SRTInIcePulses"); ap.add_argument("--max-events", type=int, default=0)
    ap.add_argument("--merge-window", type=float, default=0.2, help="ns, PMTResponseSimulator merge window (timeMergeHits default)")
    a = ap.parse_args(); os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    files = [l.strip() for l in open(a.files) if l.strip()][a.first:a.first + a.n]
    want_flav = set(a.flavours.split(",")); want_it = {{"cc": 1, "nc": 2}[s] for s in a.interactions.split(",")}
    S = simclasses.I3MCPulse.I3MCPulseSource
    SRC = {int(S.PE): 0, int(S.AFTER_PULSE): 1, int(S.EARLY_AFTER_PULSE): 2, int(S.PRE_PULSE): 3, int(S.ELASTIC_LATE_PULSE): 4, int(S.INELASTIC_LATE_PULSE): 5}
    pe = {k: [] for k in ["ev", "dom", "t", "npe", "obj"]}
    mc = {k: [] for k in ["ev", "dom", "t", "q", "src", "pe_lep", "pe_had", "pe_oth", "ap_lep", "ap_had", "ap_oth"]}
    rc = {k: [] for k in ["ev", "dom", "t", "q", "width", "atwd", "srt"]}
    EV = ["sample", "truth_class", "interaction", "primary_pdg", "E_nu_gev", "E_lep_gev", "lep_dir", "lep_type", "E_had_gev", "had_dir",
          "vertex", "nu_dir", "zenith_deg", "run", "event_id", "nu_time"]
    ev = {k: [] for k in EV}; st = dict(t0=time.time(), srt_done=True)

    def select(fr):
        if "I3MCPESeriesMapWithoutNoise" not in fr or "I3MCPESeriesMapParticleIDMap" not in fr or a.reco not in fr: return False
        if a.max_events and len(ev["run"]) >= a.max_events: return False
        w = fr["I3MCWeightDict"]; E = w["PrimaryNeutrinoEnergy"]; it = int(w["InteractionType"])
        if it not in want_it or not (a.emin <= E < a.emax): return False
        tree = fr["I3MCTree"]; nu = interacting_neutrino(tree)
        if nu is None or FLAVOUR.get(abs(int(nu.pdg_encoding))) not in want_flav: return False
        if not a.all_directions and nu.dir.z >= 0: return False
        d = tree.get_daughters(nu); v = d[0].pos if d else nu.pos
        if a.region == "deepcore_shell" and not (np.hypot(v.x - 50, v.y + 50) < 200 and -550 < v.z < -100): return False
        leps = [x for x in d if x.type in LEPTON_TYPES]; hads = [x for x in d if x.type not in LEPTON_TYPES and not x.is_neutrino]
        lep = leps[0] if leps else None; had = max(hads, key=lambda x: x.energy) if hads else None
        u = lambda p: np.array([p.dir.x, p.dir.y, p.dir.z]); h = fr["I3EventHeader"]; pdg = int(nu.pdg_encoding)
        sample = "nc_lh" if it == 2 else f"{FLAVOUR[abs(pdg)]}_lh"
        for k, v_ in zip(EV, [sample, CLASS[sample], it, pdg, float(E), float(lep.energy) if lep else np.nan, u(lep) if lep else u(nu),
                              int(lep.pdg_encoding) if lep else 0, float(sum(x.energy for x in hads)) if hads else np.nan, u(had) if had else u(nu),
                              np.array([v.x, v.y, v.z]), u(nu), float(np.degrees(w["PrimaryNeutrinoZenith"])), int(h.run_id), int(h.event_id), float(nu.time)]):
            ev[k].append(v_)
        fr["I3MCPESeriesMap"] = fr["I3MCPESeriesMapWithoutNoise"]          # PMTResponseSimulator reads <Input> + <Input>ParticleIDMap
        return True

    def dump(fr):
        e = len(ev["run"]) - 1; cls = source_class(fr["I3MCTree"])
        pes, pidm = fr["I3MCPESeriesMap"], fr["I3MCPESeriesMapParticleIDMap"]
        for om, ser in pes.items():
            if not in_ice(om) or len(ser) == 0: continue
            n = len(ser); ob = np.full(n, HADRONS, np.int8)
            if om in pidm:
                for pid, idx in pidm[om].items(): ob[np.fromiter(idx, int)] = cls.get(pid_key(pid), HADRONS)
            pe["ev"].append(np.full(n, e)); pe["dom"].append(np.full(n, dom_id(om))); pe["t"].append(np.array([p.time for p in ser]))
            pe["npe"].append(np.array([p.npe for p in ser], np.int32)); pe["obj"].append(ob)
        pm, idm = fr["I3MCPulseSeriesMapUnmerged"], fr["I3MCPulseSeriesMapUnmergedParticleIDMap"]
        for om, ps in pm.items():
            if not in_ice(om) or len(ps) == 0: continue
            n = len(ps); ob = np.full(n, HADRONS, np.int8)
            if om in idm:
                for pid, idx in idm[om].items(): ob[np.fromiter(idx, int)] = cls.get(pid_key(pid), HADRONS)
            t = np.array([p.time for p in ps]); q = np.array([p.charge for p in ps]); src = np.array([SRC.get(int(p.source), -1) for p in ps])
            o = np.argsort(t, kind="stable"); t, q, src, ob = t[o], q[o], src[o], ob[o]
            g, k = time_merge(t, q, a.merge_window); first = np.r_[0, np.flatnonzero(np.diff(g)) + 1]
            qg = np.bincount(g, q, k); tg = np.where(qg > 0, np.bincount(g, q * t, k) / np.where(qg > 0, qg, 1), t[first])
            is_ap = (src == 1) | (src == 2)
            mc["ev"].append(np.full(k, e)); mc["dom"].append(np.full(k, dom_id(om))); mc["t"].append(tg); mc["q"].append(qg); mc["src"].append(src[first])
            for nm, c in (("lep", LEPTON), ("had", HADRONS), ("oth", OTHER)):
                mc["pe_" + nm].append(np.bincount(g, (~is_ap & (ob == c)).astype(float), k).astype(np.int32))
                mc["ap_" + nm].append(np.bincount(g, (is_ap & (ob == c)).astype(float), k).astype(np.int32))
        rp = dataclasses.I3RecoPulseSeriesMap.from_frame(fr, a.reco)
        for om, ps in rp.items():
            if not in_ice(om) or len(ps) == 0: continue
            n = len(ps); wd = np.array([p.width for p in ps])
            rc["ev"].append(np.full(n, e)); rc["dom"].append(np.full(n, dom_id(om))); rc["t"].append(np.array([p.time for p in ps]))
            rc["q"].append(np.array([p.charge for p in ps])); rc["width"].append(wd); rc["atwd"].append(wd < 6.0); rc["srt"].append(np.zeros(n, bool))
        st["srt_done"] = False
        if e % 200 == 0: print(f"event {e}: {time.time() - st['t0']:.0f} s", flush=True)
        return True

    def mark_srt(fr):
        """reco pulses of the last event that are in --srt of its first InIceSplit P frame"""
        if st["srt_done"] or not ev["run"] or fr["I3EventHeader"].sub_event_stream != "InIceSplit" or a.srt not in fr: return False
        h = fr["I3EventHeader"]
        if h.run_id != ev["run"][-1] or h.event_id != ev["event_id"][-1]: return False
        keys = {(dom_id(om), round(p.time, 3)) for om, ps in dataclasses.I3RecoPulseSeriesMap.from_frame(fr, a.srt).items() for p in ps}
        e = len(ev["run"]) - 1; j = len(rc["ev"]) - 1
        while j >= 0 and rc["ev"][j][0] == e:
            rc["srt"][j] = np.array([(int(d), round(t, 3)) in keys for d, t in zip(rc["dom"][j], rc["t"][j])]); j -= 1
        st["srt_done"] = True
        return False

    tray = I3Tray()
    tray.Add("I3Reader", FilenameList=[a.gcd] + files)
    tray.context["I3RandomService"] = phys_services.I3GSLRandomService(a.seed)
    tray.Add(select, Streams=[icetray.I3Frame.DAQ])
    tray.Add("PMTResponseSimulator", "pmt", Input="I3MCPESeriesMap", Output="I3MCPulseSeriesMapUnmerged", MergeHits=False, RandomServiceName="I3RandomService")
    tray.Add(dump, Streams=[icetray.I3Frame.DAQ])
    tray.Add(mark_srt, Streams=[icetray.I3Frame.Physics])
    tray.Execute(); tray.Finish()

    cat = lambda d: {k: np.concatenate(v) if v else np.zeros(0) for k, v in d.items()}
    out = {f"pe_{k}": v for k, v in cat(pe).items()}; out.update({f"mc_{k}": v for k, v in cat(mc).items()}); out.update({f"rc_{k}": v for k, v in cat(rc).items()})
    out.update({f"ev_{k}": np.array(v) for k, v in ev.items()})
    np.savez_compressed(a.out, **out, src_names=np.array(SRC_NAMES), files=np.array(files), reco_key=a.reco, srt_key=a.srt, seed=a.seed, merge_window=a.merge_window)
    print(f"wrote {a.out}: {len(ev['run'])} events, {len(out['pe_t'])} MCPE entries, {len(out['mc_t'])} MC pulses, {len(out['rc_t'])} reco pulses "
          f"({100 * out['rc_srt'].mean() if len(out['rc_srt']) else 0:.1f} % in {a.srt}), {time.time() - st['t0']:.0f} s", flush=True)


if __name__ == "__main__":
    main()
