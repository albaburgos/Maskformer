"""Pulse-level semantic segmentation of a MaskFormer run against the per-pulse truth of the SIREN coincident sample.

  python maskformer/seg_vs_truth.py --run mf_nodes_R5_siren3/run_scratch --nodes mf_nodes_R5_siren3 --npz-dir npz_siren --clusters clusters_siren --R 5

Every pulse of a test event gets the predicted particle of its anti-kT cluster (the node): the live query (class not null) with
the largest incidence on the node; pulses of clusters beyond --max-nodes or of events without a live query get 'none'.
The truth is SOFT (2026-11-30): hit_frac [P, 3] of siren_to_npz.py gives the share of every pulse's light from the muon lepton
of the interaction (nu_muon), its hadronic cascade (nu_hadrons) and the coincident muon; pulses with no MC light are noise.
The sources are read at the granularity of the model: a 3-class model (nu_muon, nu_hadrons, muon) is scored against the three
columns, a 2-class one (neutrino / muon, or the cascade / track of the nu_e CC checkpoint) against nu_muon + nu_hadrons and muon.
Older hits files without hit_frac fall back to 1 - hit_frac_mu / hit_frac_mu (two sources).
PREDICTED FRACTIONS (2026-11-30, Alba: the reconstruction predicts the share of every particle in every pulse / DOM): the
incidence of the live queries on a node, normalised and summed per class, is the predicted light fraction of every class in
the node and so in each of its pulses (with --R 0 nodes = pulses, every pulse has its own prediction).  They are scored
against the truth fractions by their overlap sum_k min(pred_k, true_k) (charge-weighted; 1 = identical shares, equals the hard
accuracy when the prediction is one-hot), by the absolute error per source, by soft purity / efficiency per source and by a
calibration table (mean true share in bins of the predicted share).  The same per DOM: pulses of a DOM summed by charge.
seg_pulses.npz holds the truth and the predicted fractions of every test pulse.
Hard scores: a pulse of predicted source s earns its charge times the truth share of s ("soft accuracy"; = the old majority-label
accuracy when every pulse is one source's), summed over the matched pulses.  Also the hard accuracy (prediction = majority
source), the best relabelling of the predicted classes (any permutation), the cluster-granularity ceiling (every cluster to the
source with most of its light) and, per event, purity / efficiency per source (identified = both > 0.5).  Written next to the run:
  seg_report.txt      confusions (by charge and by pulse count), accuracies, per-event identification, tables in energy and size
  seg_events.csv      one row per coincident event      seg_multiplicity.csv  one row per event (all samples)
  seg_accuracy.png, seg_vs_energy.png
"""
import argparse, itertools, os, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); BASE = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from pf_nodes import pulse_labels
CAL_EDGES = np.array([0, 0.05, 0.2, 0.4, 0.6, 0.8, 0.95, 1.0001])
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#9c9c9c"
THREE = ["nu_muon", "nu_hadrons", "muon"]; TWO = ["neutrino", "muon"]


def truth_fractions(d, sl, K, tc=False):
    """[n, K] share of every pulse's light per source (NaN rows = noise / unmatched), at the granularity K of the model;
    tc: the two classes are cascade (hit_frac column 1, hadrons) and track (column 0, the muon lepton) of a neutrino-only file"""
    if "hit_frac" in d.files:
        f = d["hit_frac"][sl].astype(np.float64)
        if tc == "lephad": return f[:, :2]                       # lepton (column 0) / hadrons (column 1) of antikt_flavor_physics files
        if tc: return np.column_stack([f[:, 1], f[:, 0]])
        return f if K == 3 else np.column_stack([f[:, 0] + f[:, 1], f[:, 2]])
    if K == 3:
        raise SystemExit("a 3-class model needs hit_frac in the hits files (rerun coinc_siren/siren_to_npz.py)")
    fm = d["hit_frac_mu"][sl].astype(np.float64); par = d["hit_parent"][sl]
    fm = np.where(par == 2, np.nan, fm)
    return np.column_stack([1 - fm, fm])


def true_muon(d, sl, q):
    """true_mu = any pulse whose light is mostly the (coincident) muon's: hit_frac last column > 0.5 when present (WhaT: 'other';
    SIREN: the coincident muon, = hit_parent 1 there), else hit_parent == 1 (older files); true_mu_share = the muon's share of the
    charge of the pulses with MC light (NaN without hit_frac)"""
    if "hit_frac" in d.files:
        f = d["hit_frac"][sl].astype(np.float64); phys = np.isfinite(f[:, -1]); qp = q[phys].sum()
        return dict(true_mu=int(np.any(f[phys, -1] > 0.5)), true_mu_share=float((q[phys] * f[phys, -1]).sum() / qp) if qp > 0 else np.nan)
    return dict(true_mu=int(np.any(d["hit_parent"][sl] == 1)), true_mu_share=np.nan)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True); ap.add_argument("--nodes", required=True); ap.add_argument("--npz-dir", default=os.path.join(BASE, "npz_siren"))
    ap.add_argument("--clusters", default=os.path.join(BASE, "clusters_siren")); ap.add_argument("--R", type=int, default=5, help="0 = the nodes are the pulses")
    ap.add_argument("--max-nodes", type=int, default=256); ap.add_argument("--no-plots", action="store_true")
    a = ap.parse_args()
    z = np.load(os.path.join(a.run, "test_nodes.npz"), allow_pickle=False)
    inc, cls, off, parts, events = z["inc"], z["cls"], z["offsets"], z["part"], z["event"]; classes = [str(c) for c in z["classes"]]
    K = len(classes); N = len(off) - 1
    if K not in (2, 3): raise SystemExit(f"model classes {classes}: expected 2 or 3")
    tc = "lephad" if classes == ["lepton", "hadrons"] else classes == ["cascade", "track"]; names = classes if tc else THREE if K == 3 else TWO; NONE = K                                              # pred K = none, truth row K = noise
    samples = z["sample"] if "sample" in z.files else np.full(N, "coinc_siren")
    hits_cache, cl_cache = {}, {}
    rows = []; mult = []
    conf_n = np.zeros((K + 1, K + 1)); conf_q = np.zeros((K + 1, K + 1)); conf_ceiling_q = np.zeros((K + 1, K + 1)); conf_hard_q = np.zeros((K + 1, K + 1))
    perms = list(itertools.permutations(range(K))); perm_q = np.zeros(len(perms)); matched_q = 0.0
    ov_q = 0.0; ov_ceil_q = 0.0; mae_q = np.zeros(K); sp_num = np.zeros(K); sp_pred = np.zeros(K); sp_true = np.zeros(K)
    cal_q = np.zeros((K, len(CAL_EDGES) - 1)); cal_t = np.zeros((K, len(CAL_EDGES) - 1))
    dom_q = 0.0; dom_ov = 0.0; dom_hard = 0.0; dom_mae = np.zeros(K); dom_cal_q = np.zeros((K, len(CAL_EDGES) - 1)); dom_cal_t = np.zeros((K, len(CAL_EDGES) - 1))
    pulses = dict(part=[], event=[], offsets=[0], dom=[], q=[], truth_frac=[], pred_frac=[], pred_owner=[], node=[])
    for i in range(N):
        p = str(parts[i]); e = int(events[i]); sample = str(samples[i]); stem = f"{sample}_part_{p}"
        if stem not in hits_cache:
            hits_cache[stem] = np.load(os.path.join(a.npz_dir, stem + ".npz"), allow_pickle=False)
            cl_cache[stem] = pulse_labels(hits_cache[stem]) if a.R == 0 else np.load(os.path.join(a.clusters, f"{stem}_R{a.R}.npz"))["labels"]
        d = hits_cache[stem]; ho = d["offsets"]; sl = slice(int(ho[e]), int(ho[e + 1]))
        q = d["hits"][sl, 4].astype(np.float64); lab = cl_cache[stem][sl].astype(int)
        n_nodes = int(off[i + 1] - off[i]); node = np.where(lab < n_nodes, lab, -1)
        kind = cls[i].argmax(1); live = np.flatnonzero(kind != K)
        pred = np.full(len(q), NONE, int); Pp = np.zeros((len(q), K))                      # hard owner and predicted fractions per pulse
        if len(live) and n_nodes:
            I = inc[off[i]:off[i + 1]][:, live]; owner = I.argmax(1); node_cls = kind[live[owner]]   # class of the owner query per node
            ok = node >= 0; pred[ok] = node_cls[node[ok]]
            In = I / np.maximum(I.sum(1, keepdims=True), 1e-9)                                   # share of the node per live query
            Pn = np.column_stack([In[:, kind[live] == c].sum(1) for c in range(K)]); Pp[ok] = Pn[node[ok]]
        mult.append(dict(sample=sample, part=p, event=e, n_pulses=len(q), n_live=len(live), **{f"n_pred_{c}": int(np.sum(kind == k)) for k, c in enumerate(classes)},
                         q_in_mu_seg=float(q[pred == K - 1].sum() / q.sum()), E_vis_gev=float(d["E_vis_gev"][e]),
                         **true_muon(d, sl, q)))                                          # muon / coincident light: majority pulses + charge share (2026-12-09)
        if "hit_frac" not in d.files and "hit_frac_mu" not in d.files: continue           # the pulse-level scores need the per-pulse truth (2026-12-01: any sample with it)
        F = truth_fractions(d, sl, K, tc); phys = np.isfinite(F[:, 0]); Fz = np.nan_to_num(F)       # Fz: noise rows 0
        tq = q[:, None] * Fz                                                              # [n, K] charge of every pulse per source
        hard = np.where(phys, Fz.argmax(1), K)                                            # majority source, K = noise
        # cluster-granularity ceiling: every cluster to the source with most of its light
        ceil = np.full(len(q), NONE, int)
        for c in np.unique(lab):
            m = lab == c; s = tq[m].sum(0)
            ceil[m] = int(s.argmax()) if s.sum() > 0 else NONE
        for s in range(K + 1):
            ms = pred == s
            conf_q[:K, s] += tq[ms].sum(0); conf_q[K, s] += q[ms & ~phys].sum()
            conf_n[:K, s] += Fz[ms].sum(0); conf_n[K, s] += np.sum(ms & ~phys)
            conf_ceiling_q[:K, s] += tq[ceil == s].sum(0); conf_ceiling_q[K, s] += q[(ceil == s) & ~phys].sum()
            conf_hard_q[:K, s] += np.array([q[ms & (hard == t)].sum() for t in range(K)]); conf_hard_q[K, s] += q[ms & ~phys].sum()
        qp = q[phys].sum(); matched_q += qp
        # ---- predicted fractions against the truth fractions (pulse level, cluster-granularity ceiling, DOM level)
        ov = np.minimum(Pp, Fz).sum(1); ov_q += (q * ov)[phys].sum()
        Fc = np.zeros_like(Fz)                                                            # truth averaged over the pulses of the cluster
        for c in np.unique(lab):
            m = lab == c; Fc[m] = tq[m].sum(0) / max(q[m].sum(), 1e-9)
        ov_ceil_q += (q * np.minimum(Fc, Fz).sum(1))[phys].sum()
        mae_q += (q[:, None] * np.abs(Pp - Fz))[phys].sum(0)
        sp_num += (q[:, None] * Pp * Fz)[phys].sum(0); sp_pred += (q[:, None] * Pp)[phys].sum(0); sp_true += tq[phys].sum(0)
        for s in range(K):
            b_ = np.digitize(Pp[phys, s], CAL_EDGES) - 1
            cal_q[s] += np.bincount(b_, q[phys], len(CAL_EDGES) - 1); cal_t[s] += np.bincount(b_, tq[phys, s], len(CAL_EDGES) - 1)
        dom = d["hit_dom"][sl].astype(int); ud, di = np.unique(dom[phys], return_inverse=True)
        Qd = np.bincount(di, q[phys]); Td = np.stack([np.bincount(di, tq[phys, s]) for s in range(K)], 1) / Qd[:, None]
        Pd = np.stack([np.bincount(di, (q * Pp[:, s])[phys]) for s in range(K)], 1) / Qd[:, None]
        dom_q += Qd.sum(); dom_ov += (Qd * np.minimum(Pd, Td).sum(1)).sum(); dom_hard += (Qd * (Pd.argmax(1) == Td.argmax(1))).sum()
        dom_mae += (Qd[:, None] * np.abs(Pd - Td)).sum(0)
        for s in range(K):
            b_ = np.digitize(Pd[:, s], CAL_EDGES) - 1
            dom_cal_q[s] += np.bincount(b_, Qd, len(CAL_EDGES) - 1); dom_cal_t[s] += np.bincount(b_, Qd * Td[:, s], len(CAL_EDGES) - 1)
        pulses["part"].append(p); pulses["event"].append(e); pulses["offsets"].append(pulses["offsets"][-1] + len(q)); pulses["dom"].append(dom.astype(np.int16))
        pulses["q"].append(q.astype(np.float32)); pulses["truth_frac"].append(F.astype(np.float32)); pulses["pred_frac"].append(Pp.astype(np.float32))
        pulses["pred_owner"].append(pred.astype(np.int8)); pulses["node"].append(node.astype(np.int32))
        earned = lambda pr: float(np.sum(tq[np.arange(len(q)), np.minimum(pr, K - 1)] * (pr < K)))   # charge x truth share of the predicted source
        for j, pm in enumerate(perms):
            perm_q[j] += earned(np.where(pred < K, np.array(pm + (K,))[pred], K))
        acc = earned(pred) / qp if qp else np.nan; acc_ceil = earned(ceil) / qp if qp else np.nan
        acc_hard = float(np.sum(q[phys] * (pred[phys] == hard[phys])) / qp) if qp else np.nan
        acc_n = float(np.sum(Fz[np.arange(len(q)), np.minimum(pred, K - 1)] * (pred < K) * phys) / max(phys.sum(), 1))
        acc_best = max(earned(np.where(pred < K, np.array(pm + (K,))[pred], K)) for pm in perms) / qp if qp else np.nan
        r = dict(sample=sample, part=p, event=e, n_pulses=len(q), qtot=q.sum(), q_noise=q[~phys].sum(), n_clusters=int(lab.max()) + 1, n_nodes=n_nodes, n_live=len(live),
                 **{f"n_pred_{c}": int(np.sum(kind == k)) for k, c in enumerate(classes)},
                 acc_q=acc, acc_n=acc_n, acc_hard_q=acc_hard, acc_best_q=acc_best, acc_ceiling_q=acc_ceil,
                 overlap_q=(q * ov)[phys].sum() / qp if qp else np.nan, overlap_ceiling_q=(q * np.minimum(Fc, Fz).sum(1))[phys].sum() / qp if qp else np.nan)
        for s, nm in enumerate(names):                                                    # soft purity / efficiency from the predicted fractions
            num = (q * Pp[:, s] * Fz[:, s])[phys].sum(); qs = tq[phys, s].sum(); qpr = (q * Pp[:, s])[phys].sum()
            r[f"purity_soft_{nm}"] = num / qpr if qpr > 0 else np.nan; r[f"eff_soft_{nm}"] = num / qs if qs > 0 else np.nan
            r[f"identified_soft_{nm}"] = int(r[f"purity_soft_{nm}"] > 0.5 and r[f"eff_soft_{nm}"] > 0.5) if qs > 0 else np.nan
        n_id = 0
        for s, nm in enumerate(names):
            qs = tq[:, s].sum(); got = tq[pred == s, s].sum(); qpred = q[pred == s].sum()
            pur = got / qpred if qpred > 0 else np.nan; eff = got / qs if qs > 0 else np.nan
            r[f"q_{nm}"] = qs; r[f"purity_{nm}"] = pur; r[f"eff_{nm}"] = eff
            r[f"identified_{nm}"] = int(qs > 0 and pur > 0.5 and eff > 0.5) if qs > 0 else np.nan; n_id += int(r[f"identified_{nm}"] == 1)
        r["n_sources"] = int(np.sum(tq.sum(0) > 0)); r["all_identified"] = int(n_id == r["n_sources"])
        r.update(E_nu_gev=float(d["E_nu_gev"][e]), E_mu_gev=float(d["E_mu_gev"][e] if "E_mu_gev" in d.files else d["E_oth_gev"][e] if "E_oth_gev" in d.files else np.nan),   # WhaT: E_oth_gev (2026-12-09)
                 E_mu0_gev=float(d["E_mu0_gev"][e]) if "E_mu0_gev" in d.files else np.nan,
                 E_lep_gev=float(d["E_lep_gev"][e]) if "E_lep_gev" in d.files else np.nan, E_had_gev=float(d["E_had_gev"][e]) if "E_had_gev" in d.files else np.nan,
                 n_splits=int(d["n_splits"][e]) if "n_splits" in d.files else 1)
        rows.append(r)
    E = pd.DataFrame(rows); E.to_csv(os.path.join(a.run, "seg_events.csv"), index=False, float_format="%.4f")
    if pulses["q"]:
        np.savez_compressed(os.path.join(a.run, "seg_pulses.npz"), part=np.array(pulses["part"]), event=np.array(pulses["event"]), offsets=np.array(pulses["offsets"], np.int64),
                            **{k: np.concatenate(pulses[k]) for k in ("dom", "q", "truth_frac", "pred_frac", "pred_owner", "node")}, sources=np.array(names),
                            readme=f"test pulses of {a.run}: truth_frac / pred_frac [n, K] light share per source {names} (truth NaN = noise), pred_owner K = none, node = cluster index (-1 beyond --max-nodes)")
    M = pd.DataFrame(mult); M.to_csv(os.path.join(a.run, "seg_multiplicity.csv"), index=False, float_format="%.4f")
    pct = lambda x: f"{100 * x:.1f} %"
    out = [f"run {a.run}: {N} test events ({', '.join(f'{s_} {n_}' for s_, n_ in M['sample'].value_counts().items())}), model classes {classes} read as {names}; "
           f"anti-kT R = {a.R} m, nodes {a.nodes}; truth = soft light fractions per pulse ({'hit_frac' if 'hit_frac' in next(iter(hits_cache.values())).files else 'hit_frac_mu'})", ""]
    out.append("MULTIPLICITY: predicted segments per event (queries whose class is not null), by sample")
    for s_, g in M.groupby("sample"):
        cnt = g.n_live.value_counts().sort_index()
        out.append(f"  {s_:12s} {len(g):5d} events: segments " + ", ".join(f"{k}: {pct(v / len(g))}" for k, v in cnt.items())
                   + "; per event " + ", ".join(f"{c} {g[f'n_pred_{c}'].mean():.2f}" for c in classes) + f"; charge in {classes[-1]} segments median {g.q_in_mu_seg.median():.2f}")
    mu_col = f"n_pred_{classes[-1]}"
    if M["sample"].nunique() > 1 and (M.true_mu == 0).any():
        c = M[M.true_mu == 1]; n_ = M[M.true_mu == 0]; call_c = (c[mu_col] > 0).mean(); call_n = (n_[mu_col] == 0).mean()
        out.append(f"  EVENT CALL coincident = a {classes[-1]} segment present: coincident -> coincident {pct(call_c)}, neutrino-only -> neutrino-only {pct(call_n)}, "
                   f"balanced accuracy {pct(0.5 * (call_c + call_n))}")
    out.append("")
    if not len(E):
        txt = "\n".join(out) + "\n"; open(os.path.join(a.run, "seg_report.txt"), "w").write(txt); print(txt); return
    TR = names + ["noise"]; PR = names + ["none"]
    def table(C, title, unit):
        out.append(title); out.append("rows = truth, columns = predicted, row %" + f" ({unit}); row totals in the last column")
        out.append(f"{'':12s}" + "".join(f"{s:>12s}" for s in PR) + f"{'total':>12s}")
        for t in range(K + 1):
            tot = C[t].sum(); out.append(f"{TR[t]:12s}" + "".join(f"{100 * C[t, s] / max(tot, 1e-9):12.1f}" for s in range(K + 1)) + f"{tot:12.0f}")
        out.append("")
    table(conf_q, "PULSE CONFUSION by charge (soft truth: every pulse's charge split by its light shares)", "PE")
    table(conf_n, "PULSE CONFUSION by pulse count (soft)", "pulses")
    table(conf_ceiling_q, "CEILING: every anti-kT cluster given whole to the source with most of its light (charge)", "PE")
    diag = lambda C: np.trace(C[:K, :K]) / C[:K].sum()
    out += [f"PULSE ACCURACY on the matched pulses (noise excluded), charge-weighted: soft {pct(diag(conf_q))}, hard (prediction = majority source of the pulse) {pct(diag(conf_hard_q))}, "
            f"by pulse count {pct(diag(conf_n))}; best relabelling of the predicted classes {pct(perm_q.max() / matched_q)} (as trained {pct(perm_q[0] / matched_q)}); "
            f"cluster-granularity ceiling {pct(diag(conf_ceiling_q))}; largest source alone {pct(conf_q[:K].sum(1).max() / conf_q[:K].sum())}",
            f"   charge share of the truth: " + ", ".join(f"{TR[t]} {pct(conf_q[t].sum() / conf_q.sum())}" for t in range(K + 1)),
            f"   predicted 'none' (no live query or cluster beyond --max-nodes): {pct(conf_q[:, K].sum() / conf_q.sum())} of the charge",
            f"PER EVENT: soft pulse accuracy (charge) median {E.acc_q.median():.3f}, mean {E.acc_q.mean():.3f}; ceiling median {E.acc_ceiling_q.median():.3f}; "
            f"events with accuracy >= 0.9: {pct((E.acc_q >= 0.9).mean())}, >= 0.75: {pct((E.acc_q >= 0.75).mean())}, < 0.5: {pct((E.acc_q < 0.5).mean())}"]
    for nm in names:
        g = E[E[f"q_{nm}"] > 0]
        out.append(f"   {nm:11s} (present in {len(g)} events, median charge share {(g[f'q_{nm}'] / (g.qtot - g.q_noise)).median():.2f}): purity median {g[f'purity_{nm}'].median():.3f}, "
                   f"efficiency median {g[f'eff_{nm}'].median():.3f}, identified (both > 0.5) {pct(g[f'identified_{nm}'].mean())}")
    out += [f"   all present sources identified {pct(E.all_identified.mean())}; predicted particle count: {E.n_live.value_counts().sort_index().to_dict()} ("
            + ", ".join(f"{c} {E[f'n_pred_{c}'].mean():.2f}" for c in classes) + " per event)", ""]
    gran = "pulse" if a.R == 0 else f"R = {a.R} m cluster"
    out += [f"PREDICTED FRACTIONS per pulse (the normalised incidence of the live queries summed per class; one prediction per {gran}), charge-weighted over the matched pulses:",
            f"   overlap with the truth shares sum_k min(pred, true) {pct(ov_q / matched_q)} (hard owner {pct(diag(conf_q))}; ceiling of the {gran} granularity {pct(ov_ceil_q / matched_q)}); "
            f"per event median {E.overlap_q.median():.3f}, mean {E.overlap_q.mean():.3f}",
            "   absolute error of the predicted share: " + ", ".join(f"{nm} {mae_q[s] / matched_q:.3f}" for s, nm in enumerate(names)),
            "   soft purity / efficiency (sum q pred true / sum q pred, / sum q true): " + ", ".join(f"{nm} {sp_num[s] / max(sp_pred[s], 1e-9):.3f} / {sp_num[s] / max(sp_true[s], 1e-9):.3f}" for s, nm in enumerate(names))
            + "; identified (both > 0.5, per event) " + ", ".join(f"{nm} {pct(E[E[f'q_{nm}'] > 0][f'identified_soft_{nm}'].mean())}" for nm in names),
            "   calibration: mean TRUE share in bins of the PREDICTED share (charge-weighted; share of the matched charge in the bin in brackets)"]
    cal = lambda Cq, Ct: [f"     {nm:11s} " + "  ".join(f"{CAL_EDGES[j]:.2f}-{min(CAL_EDGES[j + 1], 1):.2f}: {Ct[s, j] / Cq[s, j]:.2f} ({100 * Cq[s, j] / Cq[s].sum():.0f} %)" if Cq[s, j] > 0 else f"{CAL_EDGES[j]:.2f}-{min(CAL_EDGES[j + 1], 1):.2f}: -" for j in range(len(CAL_EDGES) - 1)) for s, nm in enumerate(names)]
    out += cal(cal_q, cal_t)
    out += [f"PREDICTED FRACTIONS per DOM (pulses of a DOM summed by charge; {int(dom_q):d} PE on the matched DOMs): overlap {pct(dom_ov / dom_q)}, largest predicted = largest true source {pct(dom_hard / dom_q)}; "
            "absolute error " + ", ".join(f"{nm} {dom_mae[s] / dom_q:.3f}" for s, nm in enumerate(names)), "   calibration per DOM:"] + cal(dom_cal_q, dom_cal_t) + [""]
    idc = [f"identified_{nm}" for nm in names]
    mu_col = "q_muon" if "q_muon" in E else "q_track" if "q_track" in E else None   # numu_tc (siren_3ns, 2026-12-01): no coincident muon, the track IS the neutrino's muon
    def binned(col, edges, name, log=False):
        x = np.log10(E[col]) if log else E[col]; b = np.digitize(x, edges)
        out.append(f"by {name}:  bin | events | soft acc | overlap | ceiling | " + " | ".join(f"{nm} identified" for nm in names) + " | all | median muon charge share")
        for k in range(1, len(edges)):
            g = E[b == k]
            if not len(g): continue
            out.append(f"  {edges[k - 1]:g}-{edges[k]:g} | {len(g):5d} | {g.acc_q.mean():.3f} | {g.overlap_q.mean():.3f} | {g.acc_ceiling_q.mean():.3f} | "
                       + " | ".join(f"{pct(g[c_].mean()):>7s}" for c_ in idc) + f" | {pct(g.all_identified.mean()):>7s} | " + (f"{(g[mu_col] / (g.qtot - g.q_noise)).median():.2f}" if mu_col else "-"))
        out.append("")
    binned("E_nu_gev", [2, 2.5, 3, 3.5, 4.1], "log10 E_nu / GeV", log=True)
    binned("E_mu_gev", [1, 2, 2.5, 3, 3.5, 4.5], "log10 E_mu / GeV (coincident muon at the detector)", log=True)
    if K == 3 and E.E_lep_gev.notna().any():
        binned("E_lep_gev", [-1, 1, 1.5, 2, 2.5, 3, 4.1], "log10 E_lep / GeV (muon of the interaction)", log=True)
        binned("E_had_gev", [0, 1, 1.5, 2, 2.5, 3, 4.1], "log10 E_had / GeV (hadronic cascade)", log=True)
        E["lep_share"] = E.q_nu_muon / (E.q_nu_muon + E.q_nu_hadrons); binned("lep_share", [0, 0.2, 0.4, 0.6, 0.8, 1.01], "lepton share of the neutrino light")
    binned("n_pulses", [0, 50, 100, 200, 400, 1000, 10000], "pulses per event")
    if mu_col: E["mu_share"] = E[mu_col] / (E.qtot - E.q_noise); binned("mu_share", [0, 0.2, 0.4, 0.6, 0.8, 1.01], "muon charge share of the event" + ("" if mu_col == "q_muon" else " (the track)"))
    txt = "\n".join(out) + "\n"; open(os.path.join(a.run, "seg_report.txt"), "w").write(txt); print(txt)
    if a.no_plots: return
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 3.6)); bins = np.linspace(0, 1, 26)
    ax.hist(E.acc_q.dropna(), bins, histtype="step", lw=2, color=BLUE, label="MaskFormer")
    ax.hist(E.acc_ceiling_q.dropna(), bins, histtype="step", lw=2, color=ORANGE, label=f"ceiling of R = {a.R} m clusters")
    ax.set_xlabel(f"per-event soft pulse accuracy (charge-weighted, {' / '.join(names)})"); ax.set_ylabel("events"); ax.legend(frameon=False)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    fig.tight_layout(); fig.savefig(os.path.join(a.run, "seg_accuracy.png"), dpi=150); plt.close(fig)
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.4))
    for ax, col, edges, lab in zip(axs, ["E_nu_gev", "E_mu_gev", "n_pulses"], [np.linspace(2.1, 4, 8), np.linspace(1.5, 4, 8), np.array([10, 30, 60, 100, 200, 400, 800, 2000])],
                                   ["log10 E_nu / GeV", "log10 E_mu / GeV", "pulses per event"]):
        x = np.log10(E[col]) if col != "n_pulses" else E[col]; b = np.digitize(x, edges); xs, ys, cs, ids = [], [], [], []
        for k in range(1, len(edges)):
            g = E[b == k]
            if len(g) < 5: continue
            xs.append(0.5 * (edges[k - 1] + edges[k]) if col != "n_pulses" else np.sqrt(edges[k - 1] * edges[k])); ys.append(g.acc_q.mean()); cs.append(g.acc_ceiling_q.mean())
            ids.append(g.all_identified.mean())
        ax.plot(xs, ys, "o-", color=BLUE, lw=2, ms=5, label="soft pulse accuracy"); ax.plot(xs, cs, "s--", color=ORANGE, lw=2, ms=5, label="cluster ceiling")
        ax.plot(xs, ids, "^-", color=AQUA, lw=2, ms=5, label="all sources identified")
        if col == "n_pulses": ax.set_xscale("log")
        ax.set_xlabel(lab); ax.set_ylim(0, 1.02); ax.grid(alpha=0.25)
        for s in ("top", "right"): ax.spines[s].set_visible(False)
    axs[0].set_ylabel("fraction"); axs[0].legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(a.run, "seg_vs_energy.png"), dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
