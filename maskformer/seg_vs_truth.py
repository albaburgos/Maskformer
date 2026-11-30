"""Pulse-level semantic segmentation of a MaskFormer run against the per-pulse truth of the SIREN coincident sample.

  python maskformer/seg_vs_truth.py --run mf_nodes_R5_siren/run_ft --nodes mf_nodes_R5_siren --npz-dir npz_siren --clusters clusters_siren --R 5

Every pulse of a test event gets the predicted particle of its anti-kT cluster (the node): the live query (class not null) with
the largest incidence on the node, read as 'neutrino' (model class 0: 'neutrino', or 'cascade' of the nu_e CC + muon checkpoint)
or 'muon' (class 1: 'muon' / 'track'); pulses of clusters beyond --max-nodes or of events without a live query get 'none'.
The truth is hit_parent of the hits file: 0 neutrino, 1 coincident muon, 2 noise / unmatched.  Written next to the run:
  seg_report.txt      confusion matrices (by pulse count and by charge), pulse accuracy, per-event purity / efficiency,
                      the cluster-granularity ceiling (every cluster given to its majority truth) and tables in energy and size
  seg_events.csv      one row per event   seg_accuracy.png, seg_vs_energy.png
"""
import argparse, glob, os, re
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); BASE = os.path.dirname(HERE)
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#9c9c9c"
TRUTH = ["neutrino", "muon", "noise"]; PRED = ["neutrino", "muon", "none"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True); ap.add_argument("--nodes", required=True); ap.add_argument("--npz-dir", default=os.path.join(BASE, "npz_siren"))
    ap.add_argument("--clusters", default=os.path.join(BASE, "clusters_siren")); ap.add_argument("--R", type=int, default=5)
    ap.add_argument("--max-nodes", type=int, default=256); ap.add_argument("--no-plots", action="store_true")
    a = ap.parse_args()
    z = np.load(os.path.join(a.run, "test_nodes.npz"), allow_pickle=False)
    inc, cls, off, parts, events = z["inc"], z["cls"], z["offsets"], z["part"], z["event"]; classes = [str(c) for c in z["classes"]]
    n_cls = len(classes); N = len(off) - 1
    samples = z["sample"] if "sample" in z.files else np.full(N, "coinc_siren")
    hits_cache, cl_cache = {}, {}
    rows = []; mult = []; conf_n = np.zeros((3, 3)); conf_q = np.zeros((3, 3)); conf_ceiling_q = np.zeros((3, 3)); conf_swap_q = np.zeros((3, 3))
    for i in range(N):
        p = str(parts[i]); e = int(events[i]); sample = str(samples[i]); stem = f"{sample}_part_{p}"
        if stem not in hits_cache:
            hits_cache[stem] = np.load(os.path.join(a.npz_dir, stem + ".npz"), allow_pickle=False)
            cl_cache[stem] = np.load(os.path.join(a.clusters, f"{stem}_R{a.R}.npz"))["labels"]
        d = hits_cache[stem]; ho = d["offsets"]; sl = slice(int(ho[e]), int(ho[e + 1]))
        q = d["hits"][sl, 4].astype(np.float64); truth = d["hit_parent"][sl].astype(int); lab = cl_cache[stem][sl].astype(int)
        n_nodes = int(off[i + 1] - off[i]); node = np.where(lab < n_nodes, lab, -1)
        kind = cls[i].argmax(1); live = np.flatnonzero(kind != n_cls)
        pred = np.full(len(q), 2, int)                                                     # 2 = none
        if len(live) and n_nodes:
            I = inc[off[i]:off[i + 1]][:, live]; owner = I.argmax(1); node_cls = kind[live[owner]]   # class of the owner query per node
            ok = node >= 0; pred[ok] = np.minimum(node_cls[node[ok]], 2)
        mult.append(dict(sample=sample, part=p, event=e, n_pulses=len(q), n_live=len(live), n_pred_nu=int(np.sum(kind == 0)), n_pred_mu=int(np.sum(kind == 1)),
                         q_in_mu_seg=float(q[pred == 1].sum() / q.sum()), E_vis_gev=float(d["E_vis_gev"][e]), true_mu=int(np.any(truth == 1))))
        if sample != "coinc_siren" or not np.any(truth == 1): continue                   # the pulse-level scores need the two-source truth
        # cluster-granularity ceiling: every cluster to its majority (by charge) truth among neutrino / muon
        ceil = np.full(len(q), 2, int)
        for c in np.unique(lab):
            m = lab == c; qn, qm = q[m & (truth == 0)].sum(), q[m & (truth == 1)].sum()
            ceil[m] = 0 if qn >= qm and qn > 0 else 1 if qm > 0 else 2
        swap = np.where(pred < 2, 1 - pred, 2)
        for t in range(3):
            for s in range(3):
                m = (truth == t) & (pred == s); conf_n[t, s] += m.sum(); conf_q[t, s] += q[m].sum()
                conf_ceiling_q[t, s] += q[(truth == t) & (ceil == s)].sum(); conf_swap_q[t, s] += q[(truth == t) & (swap == s)].sum()
        phys = truth < 2; qp = q[phys]
        acc = float(np.sum(qp * (pred[phys] == truth[phys])) / qp.sum()) if qp.sum() else np.nan
        acc_swap = float(np.sum(qp * (swap[phys] == truth[phys])) / qp.sum()) if qp.sum() else np.nan
        acc_ceil = float(np.sum(qp * (ceil[phys] == truth[phys])) / qp.sum()) if qp.sum() else np.nan
        acc_n = float(np.mean(pred[phys] == truth[phys])) if phys.any() else np.nan
        pe = lambda s, t: (float(q[(pred == s) & (truth == t)].sum() / max(q[pred == s].sum(), 1e-9)) if (pred == s).any() else np.nan,
                           float(q[(pred == s) & (truth == t)].sum() / max(q[truth == t].sum(), 1e-9)) if (truth == t).any() else np.nan)
        mu_p, mu_e = pe(1, 1); nu_p, nu_e = pe(0, 0)
        rows.append(dict(part=p, event=e, n_pulses=len(q), qtot=q.sum(), q_nu=q[truth == 0].sum(), q_mu=q[truth == 1].sum(), q_noise=q[truth == 2].sum(),
                         n_clusters=int(lab.max()) + 1, n_nodes=n_nodes, n_live=len(live), n_pred_nu=int(np.sum(kind == 0)), n_pred_mu=int(np.sum(kind == 1)),
                         acc_q=acc, acc_n=acc_n, acc_swap_q=acc_swap, acc_ceiling_q=acc_ceil, acc_best_q=np.nanmax([acc, acc_swap]),
                         mu_purity=mu_p, mu_eff=mu_e, nu_purity=nu_p, nu_eff=nu_e,
                         mu_identified=int(mu_p > 0.5 and mu_e > 0.5), nu_identified=int(nu_p > 0.5 and nu_e > 0.5),
                         E_nu_gev=float(d["E_nu_gev"][e]), E_mu_gev=float(d["E_mu_gev"][e]), E_mu0_gev=float(d["E_mu0_gev"][e]) if "E_mu0_gev" in d.files else np.nan,
                         n_splits=int(d["n_splits"][e]) if "n_splits" in d.files else 1))
    E = pd.DataFrame(rows); E.to_csv(os.path.join(a.run, "seg_events.csv"), index=False, float_format="%.4f")
    M = pd.DataFrame(mult); M.to_csv(os.path.join(a.run, "seg_multiplicity.csv"), index=False, float_format="%.4f")
    pct = lambda x: f"{100 * x:.1f} %"
    out = [f"run {a.run}: {N} test events ({', '.join(f'{s_} {n_}' for s_, n_ in M['sample'].value_counts().items())}), model classes {classes} read as {PRED[:2]}; anti-kT R = {a.R} m, nodes {a.nodes}", ""]
    out.append("MULTIPLICITY: predicted segments per event (queries whose class is not null), by sample")
    for s_, g in M.groupby("sample"):
        cnt = g.n_live.value_counts().sort_index(); content = (g.n_pred_mu > 0).mean()
        out.append(f"  {s_:12s} {len(g):5d} events: segments " + ", ".join(f"{k}: {pct(v / len(g))}" for k, v in cnt.items())
                   + f"; with a muon segment {pct(content)}; neutrino-class segments per event {g.n_pred_nu.mean():.2f}, muon-class {g.n_pred_mu.mean():.2f}; "
                   + f"charge in muon segments median {g.q_in_mu_seg.median():.2f}")
    if M["sample"].nunique() > 1 and (M.true_mu == 0).any():
        c = M[M.true_mu == 1]; n_ = M[M.true_mu == 0]; call_c = (c.n_pred_mu > 0).mean(); call_n = (n_.n_pred_mu == 0).mean()
        out.append(f"  EVENT CALL coincident = a muon segment present: coincident -> coincident {pct(call_c)}, neutrino-only -> neutrino-only {pct(call_n)}, "
                   f"balanced accuracy {pct(0.5 * (call_c + call_n))}; exactly 2 segments in coincident {pct((c.n_live == 2).mean())}, exactly 1 in neutrino-only {pct((n_.n_live == 1).mean())}")
        edges = [2, 2.5, 3, 3.5, 4.1]; bc, bn = np.digitize(np.log10(c.E_vis_gev), edges), np.digitize(np.log10(n_.E_vis_gev), edges)
        out.append("  by log10 E_vis: " + "; ".join(f"{edges[k-1]:g}-{edges[k]:g}: coinc {pct((c.n_pred_mu[bc == k] > 0).mean())} / single {pct((n_.n_pred_mu[bn == k] == 0).mean())} (n {int((bc == k).sum())}/{int((bn == k).sum())})"
                                                     for k in range(1, len(edges)) if (bc == k).any() and (bn == k).any()))
    out.append("")
    if not len(E):
        txt = "\n".join(out) + "\n"; open(os.path.join(a.run, "seg_report.txt"), "w").write(txt); print(txt); return
    def table(C, title, unit):
        out.append(title); out.append("rows = truth, columns = predicted, row %" + f" ({unit}); row totals in the last column")
        out.append(f"{'':10s}" + "".join(f"{s:>10s}" for s in PRED) + f"{'total':>12s}")
        for t in range(3):
            tot = C[t].sum(); out.append(f"{TRUTH[t]:10s}" + "".join(f"{100 * C[t, s] / max(tot, 1e-9):10.1f}" for s in range(3)) + f"{tot:12.0f}")
        out.append("")
    table(conf_n, "PULSE CONFUSION by pulse count", "pulses"); table(conf_q, "PULSE CONFUSION by charge", "PE")
    table(conf_ceiling_q, "CEILING: every anti-kT cluster given whole to its majority truth (charge)", "PE")
    phys_q = conf_q[:2].sum(); phys_n = conf_n[:2].sum()
    acc_q = (conf_q[0, 0] + conf_q[1, 1]) / phys_q; acc_n = (conf_n[0, 0] + conf_n[1, 1]) / phys_n
    acc_sw = (conf_swap_q[0, 0] + conf_swap_q[1, 1]) / phys_q; acc_ce = (conf_ceiling_q[0, 0] + conf_ceiling_q[1, 1]) / phys_q
    out += [f"PULSE ACCURACY on the neutrino + muon pulses (noise excluded): {pct(acc_q)} of the charge, {pct(acc_n)} of the pulses; "
            f"with the two classes swapped {pct(acc_sw)}; cluster-granularity ceiling {pct(acc_ce)}; majority class alone (all pulses -> the larger source) "
            f"{pct(max(conf_q[0].sum(), conf_q[1].sum()) / phys_q)}",
            f"   charge share of the truth: neutrino {pct(conf_q[0].sum() / conf_q.sum())}, muon {pct(conf_q[1].sum() / conf_q.sum())}, noise/unmatched {pct(conf_q[2].sum() / conf_q.sum())}",
            f"   predicted 'none' (no live query or cluster beyond --max-nodes): {pct(conf_q[:, 2].sum() / conf_q.sum())} of the charge",
            f"PER EVENT: pulse accuracy (charge) median {E.acc_q.median():.3f}, mean {E.acc_q.mean():.3f}; ceiling median {E.acc_ceiling_q.median():.3f}; "
            f"events with accuracy >= 0.9: {pct((E.acc_q >= 0.9).mean())}, >= 0.75: {pct((E.acc_q >= 0.75).mean())}, < 0.5 (worse than chance or swapped): {pct((E.acc_q < 0.5).mean())}",
            f"   muon: purity median {E.mu_purity.median():.3f}, efficiency median {E.mu_eff.median():.3f}, identified (both > 0.5) {pct(E.mu_identified.mean())}",
            f"   neutrino: purity median {E.nu_purity.median():.3f}, efficiency median {E.nu_eff.median():.3f}, identified {pct(E.nu_identified.mean())}; both identified {pct((E.mu_identified & E.nu_identified).mean())}",
            f"   predicted particle count: {E.n_live.value_counts().sort_index().to_dict()} (neutrino-class objects {E.n_pred_nu.mean():.2f}, muon-class {E.n_pred_mu.mean():.2f} per event)", ""]
    def binned(col, edges, name, log=False):
        x = np.log10(E[col]) if log else E[col]; b = np.digitize(x, edges)
        out.append(f"by {name}:  bin | events | pulse acc (charge) | ceiling | mu identified | nu identified | both | median muon charge share")
        for k in range(1, len(edges)):
            g = E[b == k]
            if not len(g): continue
            lo, hi = edges[k - 1], edges[k]
            out.append(f"  {lo:g}-{hi:g} | {len(g):5d} | {g.acc_q.mean():.3f} | {g.acc_ceiling_q.mean():.3f} | {pct(g.mu_identified.mean()):>7s} | {pct(g.nu_identified.mean()):>7s} | "
                       f"{pct((g.mu_identified & g.nu_identified).mean()):>7s} | {(g.q_mu / (g.q_mu + g.q_nu)).median():.2f}")
        out.append("")
    binned("E_nu_gev", [2, 2.5, 3, 3.5, 4.1], "log10 E_nu / GeV", log=True)
    binned("E_mu_gev", [1, 2, 2.5, 3, 3.5, 4.5], "log10 E_mu / GeV (coincident muon at the detector)", log=True)
    binned("n_pulses", [0, 50, 100, 200, 400, 1000, 10000], "pulses per event")
    E["mu_share"] = E.q_mu / (E.q_mu + E.q_nu); binned("mu_share", [0, 0.2, 0.4, 0.6, 0.8, 1.01], "muon charge share of the event")
    txt = "\n".join(out) + "\n"; open(os.path.join(a.run, "seg_report.txt"), "w").write(txt); print(txt)
    if a.no_plots: return
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 3.6)); bins = np.linspace(0, 1, 26)
    ax.hist(E.acc_q.dropna(), bins, histtype="step", lw=2, color=BLUE, label="MaskFormer")
    ax.hist(E.acc_ceiling_q.dropna(), bins, histtype="step", lw=2, color=ORANGE, label=f"ceiling of R = {a.R} m clusters")
    ax.set_xlabel("per-event pulse accuracy (charge-weighted, neutrino vs muon)"); ax.set_ylabel("events"); ax.legend(frameon=False)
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
            ids.append((g.mu_identified & g.nu_identified).mean())
        ax.plot(xs, ys, "o-", color=BLUE, lw=2, ms=5, label="pulse accuracy"); ax.plot(xs, cs, "s--", color=ORANGE, lw=2, ms=5, label="cluster ceiling")
        ax.plot(xs, ids, "^-", color=AQUA, lw=2, ms=5, label="both identified")
        if col == "n_pulses": ax.set_xscale("log")
        ax.set_xlabel(lab); ax.set_ylim(0, 1.02); ax.grid(alpha=0.25)
        for s in ("top", "right"): ax.spines[s].set_visible(False)
    axs[0].set_ylabel("fraction"); axs[0].legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(a.run, "seg_vs_energy.png"), dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
