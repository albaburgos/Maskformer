"""Check of the extract_what.py dumps: per Q frame, DOM and object (lepton / hadrons / other) the photo-electrons counted in the MC
pulses (mc_pe_*) must equal the MCPEs (pe_npe by pe_obj).  A mismatch means particle ids were lost between the PEs and the pulses
(e.g. no pulse-level ParticleIDMap, for which extract_what.py falls back to hadrons).

  python check_pmt.py <study>/dump/<file>.npz [...]
"""
import sys, numpy as np
for f in sys.argv[1:]:
    d = np.load(f); nq = len(d["q_run"]); key = lambda ev, dom: ev.astype(np.int64) * 5160 + dom
    ok = True; tot = {}
    for o, nm in enumerate(("lep", "had", "oth")):
        m = d["pe_obj"] == o
        a = np.bincount(key(d["pe_ev"][m], d["pe_dom"][m]), d["pe_npe"][m], nq * 5160)
        b = np.bincount(key(d["mc_ev"], d["mc_dom"]), d["mc_pe_" + nm], nq * 5160)
        bad = np.flatnonzero(a != b); tot[nm] = (int(a.sum()), int(b.sum()), len(bad)); ok &= len(bad) == 0
    print(f"{f.split('/')[-1]}: Q frames {nq}, has_idmap {int(d['has_idmap'].sum())}/{nq}, unknown-pid PEs {int(d['n_unknown_pid'].sum())}; "
          + "; ".join(f"{k}: MCPE {x:,} vs MC-pulse PE {y:,} (DOMs differing {n})" for k, (x, y, n) in tot.items()) + f" -> {'OK' if ok else 'MISMATCH'}")
