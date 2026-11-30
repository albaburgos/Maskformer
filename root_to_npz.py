"""Sparse hit-only npz files for the anti-kt study (step 1 of 3).

  python root_to_npz.py --out npz_hits [--n-per-class 82470 --seed 0 --events-per-part 2000]

Reads the slim wavepid root parts of
  * the coincident sample  ../wavepid_format_coinc/oscnext_nue_cc_coinc  (nue CC + through-going MuonGun muon,
    PhotonHits.parentID 0 = neutrino pulse, 1 = muon pulse), all 82,470 events, and
  * the numu CC sample     ../wavepid_format/oscnext_numu_cc              (226,499 events; a random, seed-fixed subset of
    the same size is drawn so the two classes are balanced),
and writes one npz per 2000 events, keeping only the (DOM, pulse) entries that saw charge.  The dense alternative
(5160 DOMs x 6400 1-ns bins x 165k events, float32) would be ~400 GB; the sparse layout is ~1.5 GB upper bound and in
practice a few tens of MB per 80k events because oscNext events have a median of 18-80 pulses.

npz layout (one file per part, `<sample>_part_NNNN.npz`):
  hits      float32 [P, 5]   x, y, z (m, IceCube coordinates), t (ns, relative to the FIRST pulse of the event), charge (PE)
  hit_dom   int16   [P]      moduleID (row of doms_xyz.npy / part_0000_doms.json)
  hit_parent int8   [P]      0 = neutrino pulse, 1 = coincident muon pulse (always 0 for numu CC)
  offsets   int64   [N+1]    event e owns hits[offsets[e]:offsets[e+1]]
  sample    str              'coinc' or 'numucc'
  truth_class int8 [N]       0 = nue CC + coincident muon, 1 = numu CC (no second particle)
  t_first_ns float64 [N]     time of the first pulse in the ORIGINAL frame (hitTime = pulse time - primary time); add it
                             back to recover truth-referenced times.  The PFO step must not use it.
  E_vis_gev, E_nu_gev, vertex [N,3], nu_dir [N,3], n_pulses, n_doms, src_part, src_eventID  (truth bookkeeping)
  E_mu_gev, mu_dir [N,3], mu_x0 [N,3], impact_m, t_shift_ns                              (NaN for numu CC)
doms_xyz.npy  float32 [5160, 3] written once next to the parts.
"""
import argparse, glob, json, os, time
import numpy as np, pandas as pd, uproot

HERE = os.path.dirname(os.path.abspath(__file__))
COINC = os.path.join(HERE, "..", "wavepid_format_coinc", "oscnext_nue_cc_coinc")
NUMU = os.path.join(HERE, "..", "wavepid_format", "oscnext_numu_cc")


def load_part(stem):
    h = uproot.open(stem + "_hits.root")["PhotonHits"].arrays(["eventID", "hitTime", "charge", "moduleID", "parentID"], library="np")
    csv = pd.read_csv(stem + "_profile_params.csv")
    return h, csv


def pack_events(h, csv, keep_ids, xyz, sample, src_part):
    """Return dict of arrays for the events in keep_ids (hits sorted by time, t relative to first pulse)."""
    order = np.argsort(h["eventID"], kind="stable")
    eid = h["eventID"][order]
    starts = np.searchsorted(eid, keep_ids, "left"); stops = np.searchsorted(eid, keep_ids, "right")
    csv = csv.set_index("eventID").loc[keep_ids]
    hits, dom, par, off = [], [], [], [0]
    tfirst = []
    for s, e in zip(starts, stops):
        idx = order[s:e]
        t = h["hitTime"][idx]; o = np.argsort(t, kind="stable"); idx = idx[o]; t = t[o]
        m = h["moduleID"][idx]
        t0 = t[0] if len(t) else 0.0
        tfirst.append(t0)
        hits.append(np.column_stack([xyz[m], (t - t0).astype(np.float32), h["charge"][idx].astype(np.float32)]))
        dom.append(m.astype(np.int16)); par.append(h["parentID"][idx].astype(np.int8)); off.append(off[-1] + len(idx))
    n = len(keep_ids)
    out = dict(hits=np.concatenate(hits).astype(np.float32), hit_dom=np.concatenate(dom), hit_parent=np.concatenate(par),
               offsets=np.asarray(off, np.int64), sample=sample, t_first_ns=np.asarray(tfirst, np.float64),
               truth_class=np.full(n, 0 if sample == "coinc" else 1, np.int8),
               E_vis_gev=csv.E_vis_gev.to_numpy(np.float64), E_nu_gev=csv.primary_energy_gev.to_numpy(np.float64),
               vertex=csv[["vx", "vy", "vz"]].to_numpy(np.float64), nu_dir=csv[["nu_dx", "nu_dy", "nu_dz"]].to_numpy(np.float64),
               n_pulses=np.diff(off).astype(np.int32), n_doms=csv.n_doms.to_numpy(np.int32),
               src_part=np.full(n, src_part, np.int32), src_eventID=np.asarray(keep_ids, np.int32))
    nan = np.full(n, np.nan); nan3 = np.full((n, 3), np.nan)
    if sample == "coinc":
        out.update(E_mu_gev=csv.E_mu_gev.to_numpy(np.float64), mu_dir=csv[["mu_dx", "mu_dy", "mu_dz"]].to_numpy(np.float64),
                   mu_x0=csv[["mu_x0", "mu_y0", "mu_z0"]].to_numpy(np.float64), impact_m=csv.impact_m.to_numpy(np.float64),
                   t_shift_ns=csv.t_shift_ns.to_numpy(np.float64), src_part=csv.src_part.to_numpy(np.int32),
                   src_eventID=csv.src_eventID.to_numpy(np.int32))
    else:
        out.update(E_mu_gev=nan, mu_dir=nan3, mu_x0=nan3, impact_m=nan, t_shift_ns=nan)
    return out


class Writer:
    def __init__(self, outdir, sample, per_part):
        self.outdir, self.sample, self.per_part = outdir, sample, per_part
        self.buf, self.n_buf, self.part, self.total = [], 0, 0, 0

    def add(self, d):
        self.buf.append(d); self.n_buf += len(d["offsets"]) - 1
        while self.n_buf >= self.per_part:
            self.flush(self.per_part)

    def flush(self, n=None):
        if not self.buf:
            return
        merged = merge(self.buf)
        n = min(n or self.n_buf, self.n_buf)
        head, tail = split(merged, n)
        path = os.path.join(self.outdir, f"{self.sample}_part_{self.part:04d}.npz")
        np.savez_compressed(path, **head)
        self.total += n; self.part += 1
        print(f"  wrote {path}: {n} events, {len(head['hit_dom'])} hits", flush=True)
        self.buf = [tail] if tail is not None else []; self.n_buf = (len(tail["offsets"]) - 1) if tail is not None else 0


def merge(parts):
    if len(parts) == 1:
        return parts[0]
    out = {}
    for k in parts[0]:
        if k == "sample":
            out[k] = parts[0][k]
        elif k == "offsets":
            offs = [parts[0]["offsets"]]
            for p in parts[1:]:
                offs.append(p["offsets"][1:] + offs[-1][-1])
            out[k] = np.concatenate(offs)
        else:
            out[k] = np.concatenate([p[k] for p in parts])
    return out


def split(d, n):
    N = len(d["offsets"]) - 1
    if n >= N:
        return d, None
    ho = d["offsets"][n]
    head, tail = {}, {}
    for k, v in d.items():
        if k == "sample":
            head[k] = tail[k] = v
        elif k == "offsets":
            head[k] = v[:n + 1]; tail[k] = v[n:] - ho
        elif k.startswith("hit"):
            head[k] = v[:ho]; tail[k] = v[ho:]
        else:
            head[k] = v[:n]; tail[k] = v[n:]
    return head, tail


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(HERE, "npz_hits"))
    ap.add_argument("--n-per-class", type=int, default=0, help="events per class (0 = size of the coincident sample)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--events-per-part", type=int, default=2000)
    ap.add_argument("--only", choices=["coinc", "numucc"], default=None)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    doms = json.load(open(os.path.join(COINC, "part_0000_doms.json")))
    xyz = np.zeros((max(d["moduleID"] for d in doms) + 1, 3), np.float32)
    for d in doms:
        xyz[d["moduleID"]] = (d["x"], d["y"], d["z"])
    np.save(os.path.join(a.out, "doms_xyz.npy"), xyz)
    t0 = time.time()

    coinc_parts = sorted(glob.glob(os.path.join(COINC, "part_*_hits.root")))
    n_coinc = sum(len(pd.read_csv(p.replace("_hits.root", "_profile_params.csv"))) for p in coinc_parts)
    n_per = a.n_per_class or n_coinc
    print(f"coincident sample: {len(coinc_parts)} parts, {n_coinc} events; target {n_per} per class", flush=True)

    if a.only != "numucc":
        w = Writer(a.out, "coinc", a.events_per_part); left = n_per
        for p in coinc_parts:
            if left <= 0:
                break
            stem = p[:-len("_hits.root")]
            h, csv = load_part(stem)
            ids = csv.eventID.to_numpy()[:left]; left -= len(ids)
            w.add(pack_events(h, csv, ids, xyz, "coinc", int(stem[-4:])))
        w.flush(); print(f"coinc done: {w.total} events in {w.part} parts, {time.time()-t0:.0f}s", flush=True)

    if a.only != "coinc":
        numu_parts = sorted(glob.glob(os.path.join(NUMU, "part_*_hits.root")))
        sizes = [len(pd.read_csv(p.replace("_hits.root", "_profile_params.csv"))) for p in numu_parts]
        tot = sum(sizes); print(f"numu CC sample: {len(numu_parts)} parts, {tot} events", flush=True)
        rng = np.random.default_rng(a.seed)
        pick = np.sort(rng.choice(tot, size=min(n_per, tot), replace=False))
        bounds = np.concatenate([[0], np.cumsum(sizes)])
        w = Writer(a.out, "numucc", a.events_per_part)
        for i, p in enumerate(numu_parts):
            sel = pick[(pick >= bounds[i]) & (pick < bounds[i + 1])] - bounds[i]
            if len(sel) == 0:
                continue
            stem = p[:-len("_hits.root")]
            h, csv = load_part(stem)
            ids = csv.eventID.to_numpy()[sel]
            w.add(pack_events(h, csv, ids, xyz, "numucc", int(stem[-4:])))
        w.flush(); print(f"numucc done: {w.total} events in {w.part} parts, {time.time()-t0:.0f}s", flush=True)
    json.dump(dict(n_per_class=n_per, seed=a.seed, events_per_part=a.events_per_part, coinc_src=COINC, numu_src=NUMU,
                   date=time.strftime("%Y-%m-%d %H:%M")), open(os.path.join(a.out, "manifest.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
