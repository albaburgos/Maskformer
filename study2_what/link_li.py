"""One numbering for the hits files of all streams, by symlinks.

  python link_li.py --study <study> [--R 5]

match_what.py --tag writes <sample>_<stream>_part_NNNN.npz per stream, so (sample, part) repeats across the streams, while
pf_maskformer.py keys the events by (sample, part, event) and seg_vs_truth.py opens <npz-dir>/<sample>_part_<part>.npz.  Here every
hits file of a LeptonInjector stream (li_<set>_<CC|NC>) gets a part number that is unique within its sample and is linked (no copy) as
  <study>/npz_li/<sample>_part_NNNN.npz         -> ../npz/<sample>_<stream>_part_MMMM.npz
  <study>/clusters_li/<sample>_part_NNNN_R5.npz -> ../clusters/<sample>_<stream>_part_MMMM_R5.npz
with npz_li/map.csv (new stem, sample, part, stream, old stem, events).
"""
import argparse, csv, os, re
import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--study", required=True); ap.add_argument("--R", type=int, default=5)
    a = ap.parse_args()
    nz, cl = os.path.join(a.study, "npz_li"), os.path.join(a.study, "clusters_li")
    os.makedirs(nz, exist_ok=True); os.makedirs(cl, exist_ok=True)
    pat = re.compile(r"^(veto_[a-z]+)_(li_\d+_[A-Z]+)_part_(\d{4})\.npz$")
    files = sorted(f for f in os.listdir(os.path.join(a.study, "npz")) if pat.match(f))
    nxt, rows, tot = {}, [], 0
    for f in files:
        smp, stream, _ = pat.match(f).groups(); p = nxt.get(smp, 0); nxt[smp] = p + 1
        old = f[:-4]; new = f"{smp}_part_{p:04d}"
        csrc = os.path.join(a.study, "clusters", f"{old}_R{a.R}.npz")
        if not os.path.exists(csrc): raise SystemExit(f"missing clusters {csrc}")
        for src, dst in ((os.path.join("..", "npz", f), os.path.join(nz, new + ".npz")),
                         (os.path.join("..", "clusters", f"{old}_R{a.R}.npz"), os.path.join(cl, f"{new}_R{a.R}.npz"))):
            if os.path.islink(dst): os.remove(dst)
            os.symlink(src, dst)
        d = np.load(os.path.join(nz, new + ".npz")); n = len(d["offsets"]) - 1
        assert str(d["sample"]) == smp and int(d["offsets"][-1]) == len(d["hits"]), f
        rows.append([new, smp, f"{p:04d}", stream, old, n]); tot += n
    with open(os.path.join(nz, "map.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["stem", "sample", "part", "stream", "old_stem", "events"]); w.writerows(rows)
    assert len({r[0] for r in rows}) == len(rows)
    print(f"{len(rows)} LI files linked ({', '.join(f'{s} {n}' for s, n in sorted(nxt.items()))}), {tot:,} events -> {nz}, {cl}")


if __name__ == "__main__":
    main()
