"""Export holdout test events of the SIREN coincident sample with the truth AND the reconstructed (MaskFormer) label of every
pulse, for the local event display (coinc_siren/export_event/display_event.py --compare).

  python maskformer/export_display_events.py --out ../../coinc_siren/export_event/coinc_events.npz --n 20

Per pulse: hit_parent (truth: 0 neutrino, 1 coincident muon, 2 noise), pred_<run> (0 neutrino segment, 1 muon segment, 2 none),
p_mu_<run> (share of the pulse's cluster that the muon query holds, soft incidence), cluster (anti-kT R = 5 m label).
Per event: acc_<run> (charge-weighted pulse accuracy on the neutrino + muon pulses) and the truth of siren_to_npz.py.
"""
import argparse, os, glob
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); BASE = os.path.dirname(HERE)
RUNS = {"ft": "run_ft", "scratch": "run_scratch", "zeroshot": "zeroshot_holdout"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nodes", default=os.path.join(BASE, "mf_nodes_R5_siren")); ap.add_argument("--npz-dir", default=os.path.join(BASE, "npz_siren"))
    ap.add_argument("--clusters", default=os.path.join(BASE, "clusters_siren")); ap.add_argument("--R", type=int, default=5)
    ap.add_argument("--out", required=True); ap.add_argument("--n", type=int, default=20); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    preds = {}
    for tag, d in RUNS.items():
        z = np.load(os.path.join(a.nodes, d, "test_nodes.npz"), allow_pickle=False)
        preds[tag] = dict(z=z, index={(str(p), int(e)): i for i, (p, e) in enumerate(zip(z["part"], z["event"]))})
    keys = sorted(preds["ft"]["index"]); rng = np.random.default_rng(a.seed)
    hits_cache, cl_cache = {}, {}
    def hits(p):
        if p not in hits_cache:
            stem = f"coinc_siren_part_{p}"; hits_cache[p] = np.load(os.path.join(a.npz_dir, stem + ".npz"), allow_pickle=False)
            cl_cache[p] = np.load(os.path.join(a.clusters, f"{stem}_R{a.R}.npz"))["labels"]
        return hits_cache[p], cl_cache[p]
    def pulse_pred(tag, p, e, lab):
        P = preds[tag]; z = P["z"]; i = P["index"][(p, e)]; off = z["offsets"]; n_nodes = int(off[i + 1] - off[i])
        n_cls = len(z["classes"]); kind = z["cls"][i].argmax(1); live = np.flatnonzero(kind != n_cls)
        pred = np.full(len(lab), 2, int); pmu = np.full(len(lab), np.nan, np.float32)
        node = np.where(lab < n_nodes, lab, -1); ok = node >= 0
        if len(live) and n_nodes:
            I = z["inc"][off[i]:off[i + 1]][:, live]; In = I / np.maximum(I.sum(1, keepdims=True), 1e-9)
            owner = I.argmax(1); node_cls = np.minimum(kind[live[owner]], 2); pred[ok] = node_cls[node[ok]]
            mu_share = In[:, kind[live] == 1].sum(1); pmu[ok] = mu_share[node[ok]]
        return pred, pmu
    # candidates: balanced muon share, 80-600 pulses
    cands = []
    for (p, e) in keys:
        d, cl = hits(p); o = d["offsets"]; s = slice(int(o[e]), int(o[e + 1])); q = d["hits"][s, 4]; hp = d["hit_parent"][s]
        n = o[e + 1] - o[e]; qn, qm = q[hp == 0].sum(), q[hp == 1].sum()
        if 80 <= n <= 600 and 0.3 <= qm / (qn + qm) <= 0.7: cands.append((p, e, int(n)))
    pick = sorted(rng.choice(len(cands), min(a.n, len(cands)), replace=False)); sel = sorted([cands[k] for k in pick], key=lambda c: c[2])
    out = dict(hits=[], hit_parent=[], hit_frac_mu=[], hit_dom=[], cluster=[]); offsets = [0]
    for tag in RUNS: out[f"pred_{tag}"] = []; out[f"p_mu_{tag}"] = []
    ekeys = ["E_nu_gev", "E_mu_gev", "E_mu0_gev", "vertex", "nu_dir", "mu_dir", "mu_x0", "t_first_ns", "n_pulses", "event_id", "pdg"]
    ev = {k: [] for k in ekeys}; ev.update({f"acc_{tag}": [] for tag in RUNS}); src = []
    for p, e, n in sel:
        d, cl = hits(p); o = d["offsets"]; s = slice(int(o[e]), int(o[e + 1])); lab = cl[s].astype(int); q = d["hits"][s, 4].astype(float); hp = d["hit_parent"][s].astype(int)
        out["hits"].append(d["hits"][s]); out["hit_parent"].append(d["hit_parent"][s]); out["hit_frac_mu"].append(d["hit_frac_mu"][s]); out["hit_dom"].append(d["hit_dom"][s]); out["cluster"].append(lab.astype(np.int16))
        for tag in RUNS:
            pr, pm = pulse_pred(tag, p, e, lab); out[f"pred_{tag}"].append(pr.astype(np.int8)); out[f"p_mu_{tag}"].append(pm)
            phys = hp < 2; ev[f"acc_{tag}"].append(float(np.sum(q[phys] * (pr[phys] == hp[phys])) / q[phys].sum()))
        offsets.append(offsets[-1] + n)
        for k in ekeys: ev[k].append(d[k][e])
        src.append(f"coinc_siren_part_{p}.npz:{e}")
    np.savez_compressed(a.out, **{k: np.concatenate(v) for k, v in out.items()}, offsets=np.array(offsets), **{k: np.array(v) for k, v in ev.items()}, source=np.array(src),
                        runs=np.array(list(RUNS)), readme="holdout test events of the SIREN numu CC + same-direction coincident muon sample with truth (hit_parent) and MaskFormer "
                        "labels (pred_ft fine-tuned, pred_scratch, pred_zeroshot: 0 neutrino segment, 1 muon segment, 2 none); hits [x,y,z m, t ns from the first pulse, PE]")
    for k, (p, e, n) in enumerate(sel):
        print(f"{k:2d} part {p} event {e:3d} {n:4d} pulses  acc ft {ev['acc_ft'][k]:.2f} scratch {ev['acc_scratch'][k]:.2f} zeroshot {ev['acc_zeroshot'][k]:.2f}  E_nu {float(ev['E_nu_gev'][k]):.0f} E_mu {float(ev['E_mu_gev'][k]):.0f}")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
