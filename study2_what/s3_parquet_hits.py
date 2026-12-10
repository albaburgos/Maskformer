"""L2 plan step 3 input (2026-12-09, Alba: "use alex's pre-processed stage 3 event selection + maskformer"): the MaskFormer hits files are
built from the SRTInIcePulses of Alex Wen's WhaT v7 stage-3 parquets (m1: x, y, z, t, q, string_id, sensor_id per pulse), i.e. exactly
what his selection hands on.  Per-pulse truth (hit_frac, hit_parent) and event truth are ATTACHED afterwards from our own matched npz files
(match_what.py) for scoring only; the join key is (run, event_id, sub_event_id, n_pulses) and the pulses must agree one by one (t, q) --
n_pulses + the pulse check guard against key collisions.

Pulse order / layout as match_what.py: time order (ties in the truth file's order, after a (t, DOM, q) check); hits [P, 5] = DOM x, y, z, t - t_first(event), q; hit_dom = 60 (string - 1) + om - 1.
Events without a truth match are kept only with --keep-unmatched (hit_frac NaN -> no truth objects); counted either way.

  python s3_parquet_hits.py --lists lists/li_*.txt --truth "run1/npz_li_test/*_part_*.npz" --out l2/s3/npz_li [--per-part 4000]
"""
import argparse, glob, os, sys
from collections import defaultdict
import numpy as np, pyarrow.parquet as pq

HIT_KEYS = ("hits", "hit_dom", "hit_frac", "hit_parent")
SCALAR_KEYS = ("sample", "sources", "hits_source")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lists", nargs="+", required=True, help="list files, column 2 = m1 parquet")
    ap.add_argument("--truth", required=True, help="glob of matched npz files (match_what.py / build_li_bal.py layout)")
    ap.add_argument("--out", required=True); ap.add_argument("--per-part", type=int, default=4000)
    ap.add_argument("--keep-unmatched", action="store_true")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)

    # truth index: key -> (file, event index)
    T = {}; tfiles = sorted(glob.glob(a.truth)); idx = {}
    for f in tfiles:
        d = np.load(f, allow_pickle=False); T[f] = d; n = len(d["offsets"]) - 1
        for i in range(n):
            k = (int(d["run"][i]), int(d["event_id"][i]), int(d["sub_event_id"][i]), int(d["offsets"][i + 1] - d["offsets"][i]))
            idx.setdefault(k, []).append((f, i))
    print(f"truth: {len(tfiles)} files, {len(idx)} keys", flush=True)

    m1 = [l.split()[1] for L in a.lists for l in open(L) if l.strip() and len(l.split()) > 1 and l.split()[1] != "-"]
    by_sample = defaultdict(list); st = dict(parquet_events=0, matched=0, no_truth=0, pulse_mismatch=0, ambiguous=0, unmatched_kept=0)
    for p in m1:
        t = pq.read_table(p, columns=["I3EventHeader", "SRTInIcePulses"]).to_pydict()
        for h, s in zip(t["I3EventHeader"], t["SRTInIcePulses"]):
            st["parquet_events"] += 1
            dom = 60 * (np.asarray(s["string_id"]) - 1) + np.asarray(s["sensor_id"]) - 1
            tt = np.asarray(s["t"], np.float64); q = np.asarray(s["q"], np.float64)
            o = np.lexsort((q, dom, tt)); dom, tt, q = dom[o], tt[o], q[o]
            xyz = np.stack([np.asarray(s[c], np.float64)[o] for c in "xyz"], 1)
            hits = np.column_stack([xyz, tt - tt.min(), q]).astype(np.float32)
            k = (int(h["run_id"]), int(h["event_id"]), int(h["sub_event_id"]), len(tt))
            cand = []
            for f, i in idx.get(k, []):
                inv = _same(T[f], i, dom, hits)
                if inv is not None: cand.append((f, i)); dom_m, hits_m = dom[inv], hits[inv]
            if cand: dom, hits = dom_m, hits_m
            if len(cand) > 1: st["ambiguous"] += 1
            if not cand:
                st["no_truth" if k not in idx else "pulse_mismatch"] += 1
                if not a.keep_unmatched: continue
                st["unmatched_kept"] += 1; by_sample["unmatched"].append((None, None, dom, hits, p, h)); continue
            f, i = cand[0]; st["matched"] += 1
            by_sample[str(T[f]["sample"])].append((f, i, dom, hits, p, h))
    print(st, flush=True)

    for smp, evs in by_sample.items():
        for part, s0 in enumerate(range(0, len(evs), a.per_part)):
            chunk = evs[s0:s0 + a.per_part]; f0 = chunk[0][0]
            if f0 is None: raise SystemExit("--keep-unmatched output not implemented (no template truth file)")
            d0 = T[f0]; n0 = len(d0["offsets"]) - 1
            ev_keys = [k for k in d0.files if k not in HIT_KEYS + SCALAR_KEYS + ("offsets",) and d0[k].ndim >= 1 and d0[k].shape[0] == n0]
            out = {k: [] for k in ev_keys}; H = {k: [] for k in HIT_KEYS}; off = [0]; src = []
            for f, i, dom, hits, p, h in chunk:
                d = T[f]; a0, a1 = d["offsets"][i], d["offsets"][i + 1]
                for k in ev_keys: out[k].append(d[k][i])
                H["hits"].append(hits); H["hit_dom"].append(dom.astype(d["hit_dom"].dtype))
                H["hit_frac"].append(d["hit_frac"][a0:a1]); H["hit_parent"].append(d["hit_parent"][a0:a1])
                off.append(off[-1] + len(hits)); src.append(os.path.basename(p))
            res = {k: np.stack(v) for k, v in out.items()}; res.update({k: np.concatenate(v) for k, v in H.items()})
            res.update(offsets=np.array(off, np.int64), m1_file=np.array(src), **{k: d0[k] for k in SCALAR_KEYS if k in d0.files})
            fn = os.path.join(a.out, f"{smp}_part_{part:04d}.npz"); np.savez_compressed(fn, **res)
            print(f"wrote {fn}: {len(chunk)} events, {off[-1]} pulses", flush=True)


def _same(d, i, dom, hits):
    """parquet pulses (sorted by t, DOM, q) vs truth event i: None if they differ, else the index array that puts the parquet pulses
    into the truth file's pulse order"""
    a0, a1 = d["offsets"][i], d["offsets"][i + 1]; th = d["hits"][a0:a1]; td = d["hit_dom"][a0:a1]
    to = np.lexsort((th[:, 4], td, th[:, 3]))
    if not (np.array_equal(td[to], dom) and np.allclose(th[to, 3], hits[:, 3], atol=0.05) and np.allclose(th[to, 4], hits[:, 4], atol=1e-3)):
        return None
    inv = np.empty_like(to); inv[to] = np.arange(len(to)); return inv


if __name__ == "__main__":
    main()
