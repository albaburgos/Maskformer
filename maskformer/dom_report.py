"""Per-DOM truth against reconstruction of the light shares (final choice 2026-11-30: 2 objects = the neutrino interaction and the
coincident muon, soft truth).  Reads seg_pulses.npz of a run (seg_vs_truth.py): for every test pulse the true light fractions
(hit_frac of siren_to_npz.py) and the fractions the MaskFormer predicts.  Pulses are summed per DOM by charge:
   true share of the coincident muon on the DOM  t = sum_pulses q x true_mu / sum q          (matched pulses; noise pulses excluded)
   reconstructed share                            p = sum_pulses q x pred_mu / sum q
and 1 - t, 1 - p are the neutrino shares.  Written next to the run:
  dom_report.txt   overlap / absolute error per DOM, calibration both ways (mean reconstructed share in bins of the true share and the
                   reverse), DOM classes pure-neutrino / mixed / pure-muon (truth vs reco), tables in DOM charge, pulses per DOM and
                   the DOM's distance to the muon track
  dom_shares.csv   one row per DOM: part, event, dom, string, om, x, y, z, Q, n_pulses, q_noise, true_mu, reco_mu, true_nu, reco_nu
  dom_shares.png   2D histogram true vs reconstructed muon share (charge-weighted), calibration curves, residual distribution
  dom_delta.png    per-DOM delta = reconstructed - true muon share: distribution (by DOM count and by charge), and its median with the
                   16-84 % band against the true share and against the DOM charge
  python maskformer/dom_report.py --run mf_nodes_R0_siren_soft/run_ft
"""
import argparse, os
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); BASE = os.path.dirname(HERE)
EDGES = np.array([0, 0.05, 0.2, 0.4, 0.6, 0.8, 0.95, 1.0001]); BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#9c9c9c"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True); ap.add_argument("--npz-dir", default=os.path.join(BASE, "npz_siren")); ap.add_argument("--no-plots", action="store_true")
    a = ap.parse_args()
    z = np.load(os.path.join(a.run, "seg_pulses.npz"), allow_pickle=False); names = [str(s) for s in z["sources"]]; K = len(names)
    mu = K - 1                                                                        # the coincident muon is the last source (2 or 3 classes)
    off = z["offsets"]; N = len(off) - 1; T = z["truth_frac"].astype(float); P = z["pred_frac"].astype(float); q = z["q"].astype(float); dom = z["dom"].astype(int)
    phys = np.isfinite(T[:, 0]); Tz = np.nan_to_num(T)
    doms_xyz = np.load(os.path.join(BASE, "common", "doms_xyz.npy"))
    rows = []
    for i in range(N):
        sl = slice(off[i], off[i + 1]); d = dom[sl]; ok = phys[sl]; qq = q[sl]
        ud, inv = np.unique(d, return_inverse=True)
        Q = np.bincount(inv, qq * ok); Qn = np.bincount(inv, qq * ~ok); npul = np.bincount(inv, ok)
        tm = np.bincount(inv, qq * ok * Tz[sl, mu]) / np.maximum(Q, 1e-9); pm = np.bincount(inv, qq * ok * P[sl, mu]) / np.maximum(Q, 1e-9)
        pnone = np.bincount(inv, qq * ok * (1 - P[sl].sum(1))) / np.maximum(Q, 1e-9)   # charge without a live query (beyond --max-nodes)
        keep = Q > 0
        rows.append(pd.DataFrame(dict(part=str(z["part"][i]), event=int(z["event"][i]), dom=ud[keep], string=ud[keep] // 60 + 1, om=ud[keep] % 60 + 1,
                                      x=doms_xyz[ud[keep], 0], y=doms_xyz[ud[keep], 1], z=doms_xyz[ud[keep], 2], Q=Q[keep], n_pulses=npul[keep], q_noise=Qn[keep],
                                      true_mu=tm[keep], reco_mu=pm[keep], reco_none=pnone[keep])))
    D = pd.concat(rows, ignore_index=True); D["true_nu"] = 1 - D.true_mu; D["reco_nu"] = 1 - D.reco_mu - D.reco_none
    # distance of the DOM to the coincident muon track (truth of the hits file)
    hits = {}; dist = np.full(len(D), np.nan)
    for (p, e), g in D.groupby(["part", "event"]):
        if p not in hits:
            f = os.path.join(a.npz_dir, f"coinc_siren_part_{p}.npz")                   # SIREN only; WhaT files have no point on the muon track
            hits[p] = np.load(f, allow_pickle=False) if os.path.exists(f) else None
        h = hits[p]
        if h is None or "mu_x0" not in h.files: continue                              # distance stays NaN (2026-12-09)
        u = h["mu_dir"][e]; x0 = h["mu_x0"][e]; r = g[["x", "y", "z"]].to_numpy() - x0
        dist[g.index] = np.linalg.norm(r - np.outer(r @ u, u), axis=1)
    D["d_track_m"] = dist
    D.to_csv(os.path.join(a.run, "dom_shares.csv"), index=False, float_format="%.4f")
    W = D.Q.to_numpy(); t = D.true_mu.to_numpy(); p = D.reco_mu.to_numpy(); res = p - t
    wm = lambda v, w=W: float(np.sum(w * v) / w.sum())
    pct = lambda x: f"{100 * x:.1f} %"
    overlap = wm(np.minimum(p, t) + np.minimum(1 - p - D.reco_none.to_numpy(), 1 - t))
    out = [f"run {a.run}: {len(D)} DOMs with matched light in {N} test events ({W.sum():.0f} PE); sources {names}: '{names[mu]}' = the coincident muon, "
           f"the rest = the neutrino interaction; shares per DOM are charge-weighted over its pulses", "",
           f"OVERLAP of the reconstructed with the true shares per DOM (charge-weighted): {pct(overlap)}; mean absolute error of the muon share {wm(np.abs(res)):.3f} "
           f"(median over DOMs {np.median(np.abs(res)):.3f}); bias (reco - true) {wm(res):+.3f}; charge-weighted correlation {np.corrcoef(t * np.sqrt(W), p * np.sqrt(W))[0, 1]:.3f}",
           f"   DOMs within 0.1 of the truth {pct(wm((np.abs(res) < 0.1).astype(float)))} of the charge ({pct(np.mean(np.abs(res) < 0.1))} of the DOMs), within 0.2 "
           f"{pct(wm((np.abs(res) < 0.2).astype(float)))} ({pct(np.mean(np.abs(res) < 0.2))}); larger source right {pct(wm(((p > 0.5) == (t > 0.5)).astype(float)))}",
           f"   charge without a live query on the DOM (pulses beyond --max-nodes): {pct(wm(D.reco_none.to_numpy()))}", ""]
    def calib(x, y, lab_x, lab_y):
        b = np.digitize(x, EDGES) - 1; out.append(f"{lab_y} in bins of {lab_x} (charge-weighted; share of the charge in the bin):")
        out.append("   " + "  ".join(f"{EDGES[j]:.2f}-{min(EDGES[j + 1], 1):.2f}: {wm(y[b == j], W[b == j]):.2f} ({100 * W[b == j].sum() / W.sum():.0f} %)" if (b == j).any() else f"{EDGES[j]:.2f}-{min(EDGES[j + 1], 1):.2f}: -" for j in range(len(EDGES) - 1)))
    calib(t, p, "the TRUE muon share", "mean RECONSTRUCTED muon share"); calib(p, t, "the RECONSTRUCTED muon share", "mean TRUE muon share"); out.append("")
    cls = lambda v: np.where(v < 0.2, 0, np.where(v > 0.8, 2, 1)); ct, cp = cls(t), cls(p); CN = ["neutrino (mu < 0.2)", "mixed", "muon (mu > 0.8)"]
    out.append("DOM CLASSES by the muon share, rows = truth, columns = reconstruction, row % of the charge (row total in PE):")
    out.append(f"{'':22s}" + "".join(f"{c:>22s}" for c in CN))
    for i_, c in enumerate(CN):
        m = ct == i_; tot = W[m].sum(); out.append(f"{c:22s}" + "".join(f"{100 * W[m & (cp == j)].sum() / max(tot, 1e-9):22.1f}" for j in range(3)) + f"   {tot:10.0f}")
    out.append("")
    def binned(col, edges, name, log=False):
        x = np.log10(D[col].to_numpy()) if log else D[col].to_numpy(); b = np.digitize(x, edges)
        out.append(f"by {name}:  bin | DOMs | charge share | mean |reco - true| | bias | within 0.2 | larger source right | mean true muon share")
        for k in range(1, len(edges)):
            m = b == k
            if not m.any(): continue
            w = W[m]; out.append(f"  {edges[k - 1]:g}-{edges[k]:g} | {m.sum():6d} | {pct(w.sum() / W.sum()):>6s} | {wm(np.abs(res[m]), w):.3f} | {wm(res[m], w):+.3f} | "
                                 f"{pct(wm((np.abs(res[m]) < 0.2).astype(float), w))} | {pct(wm(((p[m] > 0.5) == (t[m] > 0.5)).astype(float), w))} | {wm(t[m], w):.2f}")
        out.append("")
    binned("Q", [0, 1, 2, 5, 10, 30, 100, 1e6], "DOM charge / PE"); binned("n_pulses", [0, 1.5, 2.5, 4.5, 8.5, 1e6], "matched pulses on the DOM (1, 2, 3-4, 5-8, >8)")
    binned("d_track_m", [0, 20, 40, 70, 100, 150, 1e4], "distance of the DOM to the coincident muon track / m")
    txt = "\n".join(out) + "\n"; open(os.path.join(a.run, "dom_report.txt"), "w").write(txt); print(txt)
    if a.no_plots: return
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 3, figsize=(12.5, 3.8))
    ax = axs[0]; H, xe, ye = np.histogram2d(t, p, bins=20, range=[[0, 1], [0, 1]], weights=W)
    im = ax.pcolormesh(xe, ye, (H / H.sum(1, keepdims=True).clip(1e-9)).T, cmap="Blues", vmin=0, vmax=0.5); ax.plot([0, 1], [0, 1], "--", color=GREY, lw=1)
    ax.set_xlabel("true muon share of the DOM light"); ax.set_ylabel("reconstructed muon share"); ax.set_title("row-normalised, charge-weighted", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046)
    ax = axs[1]; c = 0.5 * (EDGES[:-1] + np.minimum(EDGES[1:], 1)); b = np.digitize(t, EDGES) - 1; b2 = np.digitize(p, EDGES) - 1
    ax.plot(c, [wm(p[b == j], W[b == j]) if (b == j).any() else np.nan for j in range(len(c))], "o-", color=BLUE, lw=2, label="mean reco in bins of truth")
    ax.plot([wm(p[b2 == j], W[b2 == j]) if (b2 == j).any() else np.nan for j in range(len(c))], [wm(t[b2 == j], W[b2 == j]) if (b2 == j).any() else np.nan for j in range(len(c))], "s-", color=ORANGE, lw=2, label="mean truth in bins of reco")
    ax.plot([0, 1], [0, 1], "--", color=GREY, lw=1); ax.set_xlabel("true muon share"); ax.set_ylabel("reconstructed muon share"); ax.legend(frameon=False, fontsize=8)
    ax = axs[2]; ax.hist(res, np.linspace(-1, 1, 41), weights=W / W.sum(), color=AQUA, alpha=0.8)
    ax.set_xlabel("reconstructed - true muon share per DOM"); ax.set_ylabel("charge fraction"); ax.set_title(f"MAE {wm(np.abs(res)):.3f}, within 0.2: {pct(wm((np.abs(res) < 0.2).astype(float)))}", fontsize=9)
    for ax in axs:
        for s in ("top", "right"): ax.spines[s].set_visible(False)
    fig.suptitle(f"{a.run}: light share of the coincident muon per DOM, truth vs reconstruction ({len(D)} DOMs, {N} events)", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(a.run, "dom_shares.png"), dpi=150); plt.close(fig)
    # ---- the per-DOM delta on its own
    def wq(v, w, qs):
        o = np.argsort(v); cw = np.cumsum(w[o]); return np.interp(np.asarray(qs) * cw[-1], cw, v[o])
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.9))
    ax = axs[0]; bins = np.linspace(-1, 1, 41)
    ax.hist(res, bins, weights=np.ones_like(res) / len(res), histtype="step", lw=2, color=BLUE)
    ax.hist(res, bins, weights=W / W.sum(), histtype="step", lw=2, color=ORANGE)
    ax.text(0.98, 0.95, f"per DOM (n = {len(D)})\nmedian {np.median(res):+.3f}, MAE {np.mean(np.abs(res)):.3f}", color=BLUE, ha="right", va="top", transform=ax.transAxes, fontsize=8)
    ax.text(0.98, 0.78, f"charge-weighted\nmedian {wq(res, W, 0.5):+.3f}, MAE {wm(np.abs(res)):.3f}", color=ORANGE, ha="right", va="top", transform=ax.transAxes, fontsize=8)
    ax.axvline(0, color=GREY, lw=1, ls="--"); ax.set_xlabel("delta = reconstructed - true muon share of the DOM light"); ax.set_ylabel("fraction of DOMs / of charge")
    for ax, x, edges, lab, log in ((axs[1], t, np.linspace(0, 1, 11), "true muon share of the DOM", False),
                                   (axs[2], D.Q.to_numpy(), np.array([0.2, 0.5, 1, 2, 5, 10, 30, 100, 1000, 1e5]), "DOM charge / PE", True)):
        b = np.digitize(x, edges) - 1; xs, med, lo, hi, cnt = [], [], [], [], []
        for j in range(len(edges) - 1):
            m = b == j
            if m.sum() < 20: continue
            qs = wq(res[m], W[m], [0.16, 0.5, 0.84]); xs.append(np.sqrt(edges[j] * edges[j + 1]) if log else 0.5 * (edges[j] + edges[j + 1]))
            lo.append(qs[0]); med.append(qs[1]); hi.append(qs[2]); cnt.append(m.sum())
        ax.fill_between(xs, lo, hi, color=BLUE, alpha=0.18, lw=0, label="16-84 % of the charge"); ax.plot(xs, med, "o-", color=BLUE, lw=2, ms=5, label="median (charge-weighted)")
        ax.axhline(0, color=GREY, lw=1, ls="--"); ax.set_xlabel(lab); ax.set_ylabel("delta (reconstructed - true muon share)"); ax.set_ylim(-1, 1)
        if log: ax.set_xscale("log")
        ax.legend(frameon=False, fontsize=8, loc="upper right" if not log else "lower right")
    for ax in axs:
        for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
    fig.suptitle(f"{a.run}: per-DOM delta of the light share assigned to the coincident muon ({len(D)} DOMs, {N} events)", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(a.run, "dom_delta.png"), dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
