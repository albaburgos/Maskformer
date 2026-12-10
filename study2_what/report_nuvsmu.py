"""Coincident-muon tagging and muon light share of a neutrino / muon MaskFormer run.

  python report_nuvsmu.py --run <run dir> --npz-dir <hits files> [--label name] [--coinc-min 0.05]

Inputs: seg_multiplicity.csv of the run (seg_vs_truth.py: n_pred_muon, q_in_mu_seg = predicted muon share of the reco charge,
true_mu_share = true muon share of the charge of the pulses with MC light) and the hits files for the event truth:
s = q_oth_mc / q_mc (muon share of the MC charge), the stream and the event keys.
  coincident = s >= --coinc-min (also reported for s > 0 and s >= 0.2), single = s == 0, tagged = a muon segment is predicted
-> <run>/nuvsmu.md, nuvsmu.png and nuvsmu_events.csv (one row per event with run, event_id, sub_event_id)
"""
import argparse, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

E_EDGES = [2, 3, 3.5, 4, 4.5, 5, 5.5, 6, 7.5]; S_EDGES = [0.05, 0.1, 0.2, 0.4, 0.6, 1.0001]; CAL = [0, 0.05, 0.2, 0.4, 0.6, 0.8, 1.0001]
pct = lambda x: f"{100 * x:.1f} %" if np.isfinite(x) else "-"


def md(df, floatfmt=".3f"):
    """markdown table without the tabulate package"""
    cell = lambda v: format(v, floatfmt) if isinstance(v, (float, np.floating)) else str(v)
    return "\n".join(["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
                     + ["| " + " | ".join(cell(v) for v in r) + " |" for r in df.itertuples(index=False)])


def load(run, npz_dir):
    M = pd.read_csv(os.path.join(run, "seg_multiplicity.csv"), dtype={"part": str})
    s, stream = np.empty(len(M)), np.empty(len(M), object); keys = {k: np.zeros(len(M), np.int64) for k in ("run", "event_id", "sub_event_id")}
    for (smp, p), g in M.groupby(["sample", "part"]):
        d = np.load(os.path.join(npz_dir, f"{smp}_part_{p}.npz"), allow_pickle=False); e = g.event.to_numpy()
        t = d["q_lep_mc"] + d["q_had_mc"] + d["q_oth_mc"]; sh = np.where(t > 0, d["q_oth_mc"] / np.where(t > 0, t, 1), 0.0)
        s[g.index] = sh[e]; stream[g.index] = d["stream"][e]
        for k in keys: keys[k][g.index] = d[k][e]
    M["s"], M["stream"], M["tagged"] = s, stream, M.n_pred_muon > 0
    for k, v in keys.items(): M[k] = v                                        # I3EventHeader keys: the join with the m1 parquet
    return M


def tag_table(M, key, edges=None, cmin=0.05):
    rows = []
    groups = M.groupby(pd.cut(M[key], edges, right=False), observed=False) if edges is not None else M.groupby(key)
    for k, g in groups:
        c = g[g.s >= cmin]; n = g[g.s == 0]; t = g[g.tagged]
        rows.append(dict(bin=str(k), events=len(g), coincident=len(c), coinc_rate=pct(len(c) / max(len(g), 1)),
                         efficiency=pct(c.tagged.mean() if len(c) else np.nan), false_tag=pct(n.tagged.mean() if len(n) else np.nan),
                         purity=pct((t.s >= cmin).mean() if len(t) else np.nan)))
    return pd.DataFrame(rows)


def headline(M, cmin):
    c = M[M.s >= cmin]; n = M[M.s == 0]; t = M[M.tagged]; ct = c[c.tagged]
    err = (ct.q_in_mu_seg - ct.true_mu_share).abs()
    return dict(events=len(M), coincident=len(c), coinc_rate=len(c) / max(len(M), 1), efficiency=c.tagged.mean() if len(c) else np.nan,
                eff_s20=M[M.s >= 0.2].tagged.mean() if (M.s >= 0.2).any() else np.nan, false_tag=n.tagged.mean() if len(n) else np.nan,
                purity=(t.s >= cmin).mean() if len(t) else np.nan, tagged=len(t), share_mae=err.mean() if len(ct) else np.nan,
                share_bias=(ct.q_in_mu_seg - ct.true_mu_share).median() if len(ct) else np.nan, within_01=(err < 0.1).mean() if len(ct) else np.nan)


def report(run, M, cmin, label):
    L = [f"# nuvsmu: {label}", "", f"run `{run}`; coincident = muon ('other') share of the MC charge s >= {cmin}; single = s == 0; "
         "tagged = a live muon object.  Purity at the coincidence rate of the scored events.", ""]
    h = headline(M, cmin)
    L += [f"## all scored events: {h['events']:,} events, {h['coincident']:,} coincident ({pct(h['coinc_rate'])})", "",
          "| efficiency | eff. s >= 0.2 | false tag (single) | tagged | purity | share MAE (tagged coinc) | share bias | |err| < 0.1 |",
          "|---|---|---|---|---|---|---|---|",
          f"| {pct(h['efficiency'])} | {pct(h['eff_s20'])} | {pct(h['false_tag'])} | {h['tagged']:,} | {pct(h['purity'])} | "
          f"{h['share_mae']:.3f} | {h['share_bias']:+.3f} | {pct(h['within_01'])} |", ""]
    for lo in (1e-9, 0.2):
        c = M[M.s >= lo]; L.append(f"- coincident defined as s {'> 0' if lo < 1e-6 else '>= 0.2'}: {len(c):,} events, efficiency {pct(c.tagged.mean())}, "
                                   f"purity {pct((M[M.tagged].s >= lo).mean())}")
    M = M.assign(lE=np.log10(M.E_vis_gev.clip(lower=1)))
    for title, key, edges in (("vs log10 E_vis / GeV", "lE", E_EDGES), ("vs muon share s (coincident only)", "s", S_EDGES), ("per stream", "stream", None)):
        sub = M if key != "s" else M[M.s >= cmin]
        L += ["", f"## tagging {title}", "", md(tag_table(sub, key, edges, cmin))]
    ct = M[(M.s >= cmin) & M.tagged]; ft = M[(M.s == 0) & M.tagged]
    cal = ct.groupby(pd.cut(ct.q_in_mu_seg, CAL, right=False), observed=False).agg(n=("s", "size"), true_share=("true_mu_share", "mean"), pred_share=("q_in_mu_seg", "mean"))
    L += ["", "## muon light share in the tagged coincident events (reco charge)", "", md(cal.reset_index().astype({"q_in_mu_seg": str})), "",
          f"- false tags (single events tagged): {len(ft):,}, predicted muon share median {ft.q_in_mu_seg.median():.3f}" if len(ft) else "- no false tags",
          "- pulse / DOM overlap and per-source purity: see seg_report.txt, dom_report.txt"]
    open(os.path.join(run, "nuvsmu.md"), "w").write("\n".join(L) + "\n")
    cols = ["stream", "run", "event_id", "sub_event_id", "sample", "part", "event", "E_vis_gev", "s", "true_mu_share", "tagged", "q_in_mu_seg", "n_live"]
    M[[c for c in cols if c in M]].rename(columns={"s": "true_mu_share_mc", "true_mu_share": "true_mu_share_reco", "q_in_mu_seg": "pred_mu_share_reco"}) \
        .to_csv(os.path.join(run, "nuvsmu_events.csv"), index=False, float_format="%.4f")
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    e = tag_table(M, "lE", E_EDGES, cmin); x = 0.5 * (np.array(E_EDGES[:-1]) + np.array(E_EDGES[1:]))
    f = lambda col: [float(v.rstrip(" %")) if v != "-" else np.nan for v in e[col]]
    ax[0].plot(x, f("efficiency"), "o-", label="efficiency (coincident)"); ax[0].plot(x, f("false_tag"), "s-", label="false tag (single)")
    ax[0].plot(x, f("purity"), "^-", label="purity"); ax[0].set(xlabel="log10 E_vis / GeV", ylabel="%", ylim=(0, 100), title=label); ax[0].legend(fontsize=8)
    c = M[M.s >= cmin]; sb = pd.cut(c.s, S_EDGES, right=False); ef = c.groupby(sb, observed=False).tagged.mean() * 100
    ax[1].plot(0.5 * (np.array(S_EDGES[:-1]) + np.array(S_EDGES[1:])), ef.values, "o-"); ax[1].set(xlabel="true muon share s (MC charge)", ylabel="efficiency %", ylim=(0, 100))
    ax[2].hist2d(ct.true_mu_share, ct.q_in_mu_seg, bins=25, range=[[0, 1], [0, 1]], cmap="Blues", cmin=1); ax[2].plot([0, 1], [0, 1], "k--", lw=1)
    ax[2].set(xlabel="true muon share (reco charge)", ylabel="predicted muon share", title="tagged coincident events")
    fig.tight_layout(); fig.savefig(os.path.join(run, "nuvsmu.png"), dpi=120); plt.close(fig)
    print(f"{label}: wrote {run}/nuvsmu.md, nuvsmu.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True); ap.add_argument("--npz-dir", required=True)
    ap.add_argument("--label"); ap.add_argument("--coinc-min", type=float, default=0.05)
    a = ap.parse_args()
    report(a.run, load(a.run, a.npz_dir), a.coinc_min, a.label or os.path.basename(a.run.rstrip("/")))


if __name__ == "__main__":
    main()
