"""L2 plan step 3 report (2026-12-09; MuonGun part dropped 2026-12-10): MaskFormer (trained on LI Level2) applied at inference to
Alex Wen's WhaT v7 stage-3 events (SRTInIcePulses from his parquets, s3_parquet_hits.py).  Can it remove the coincident muons?

Input = seg_vs_truth.py output (<run>/seg_multiplicity.csv: n_pred_neutrino, n_pred_muon, q_in_mu_seg = predicted muon share of the
event's reco charge, true_mu_share = true muon share of the charge of the pulses with MC light) on the run1 LI stage-3 test events
(event % 5 == 0 of the % 5 == 0 files, natural rate), event truth s = q_oth_mc / q_mc:
  coincident (s >= --coinc-min)  neutrino + overlay muon: the muon light should be found and removed, the neutrino kept
  single (s = 0)                 neutrino only: no muon should be found, nothing removed
Removal of the muon light = the pulses of the predicted muon object; its quality = |predicted - true muon share|, per s bin.
Counts are unweighted.  -> <out>.md + <out>.png

  python s3_report.py --li-run l2/s3/mf_nodes_R5_li/l2_scratch --li-npz l2/s3/npz_li --out l2/s3_report
"""
import argparse, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

S_EDGES = [0.05, 0.1, 0.2, 0.4, 0.6, 1.0001]
pct = lambda x: f"{100 * x:.1f} %" if np.isfinite(x) else "-"


def li_share(M, npz_dir):
    s = np.full(len(M), np.nan)
    for (smp, p), g in M.groupby(["sample", "part"]):
        d = np.load(os.path.join(npz_dir, f"{smp}_part_{p}.npz"), allow_pickle=False); e = g.event.to_numpy()
        t = d["q_lep_mc"] + d["q_had_mc"] + d["q_oth_mc"]; s[g.index] = np.where(t > 0, d["q_oth_mc"] / np.where(t > 0, t, 1), 0.0)[e]
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--li-run", required=True); ap.add_argument("--li-npz", required=True)
    ap.add_argument("--coinc-min", type=float, default=0.05); ap.add_argument("--out", required=True); ap.add_argument("--label", default="")
    a = ap.parse_args()
    L = pd.read_csv(os.path.join(a.li_run, "seg_multiplicity.csv"), dtype={"part": str}); L["s"] = li_share(L, a.li_npz)
    single, coinc = L[L.s == 0], L[L.s >= a.coinc_min]
    err = lambda D: np.abs(D.q_in_mu_seg - D.true_mu_share)
    o = [f"# Stage-3 coincident-muon removal {a.label}", "",
         f"LI stage-3 test events (Alex's v7 parquet pulses): {len(L)}; single s = 0: {len(single)}, coincident s >= {a.coinc_min}: {len(coinc)} "
         f"({pct(len(coinc) / max(len(L), 1))}), in between: {len(L) - len(single) - len(coinc)}. Unweighted counts.", "",
         "## Coincident events: muon found and removed, neutrino kept", "",
         "| true muon share s | events | muon found | neutrino kept | removed share (median) | true share (median) | abs error mean | within 0.1 |",
         "|---|---|---|---|---|---|---|---|"]
    for lo, hi in zip(S_EDGES[:-1], S_EDGES[1:]):
        D = coinc[(coinc.s >= lo) & (coinc.s < hi)]
        if len(D) == 0: continue
        o.append(f"| {lo:.2f}-{min(hi, 1):.2f} | {len(D)} | {pct(np.mean(D.n_pred_muon > 0))} | {pct(np.mean(D.n_pred_neutrino > 0))} | "
                 f"{D.q_in_mu_seg.median():.3f} | {D.true_mu_share.median():.3f} | {err(D).mean():.3f} | {pct(np.mean(err(D) <= 0.1))} |")
    o.append(f"| all >= {a.coinc_min} | {len(coinc)} | {pct(np.mean(coinc.n_pred_muon > 0))} | {pct(np.mean(coinc.n_pred_neutrino > 0))} | "
             f"{coinc.q_in_mu_seg.median():.3f} | {coinc.true_mu_share.median():.3f} | {err(coinc).mean():.3f} | {pct(np.mean(err(coinc) <= 0.1))} |")
    tagged = L.n_pred_muon > 0
    o += ["", "## Single events: nothing should be removed", "",
          f"- false muon object: {pct(np.mean(single.n_pred_muon > 0))} of single events; light removed from them: mean {single.q_in_mu_seg.mean():.4f} of the charge",
          f"- neutrino lost (no neutrino object): {pct(np.mean(single.n_pred_neutrino == 0))}", "",
          "## As a coincidence tag", "",
          f"- efficiency (coincident with a muon object) {pct(np.mean(coinc.n_pred_muon > 0))}; purity (tagged events that are coincident) "
          f"{pct(np.mean(L.s[tagged] >= a.coinc_min)) if tagged.any() else '-'} ({int(tagged.sum())} tagged)", ""]
    open(a.out + ".md", "w").write("\n".join(o)); print("\n".join(o))

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666"})
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].plot([0, 1], [0, 1], color="#c3c3c3", lw=1)
    ax[0].scatter(coinc.true_mu_share, coinc.q_in_mu_seg, s=8, color="#257de0", alpha=0.5, lw=0, label=f"coincident ({len(coinc)})")
    ax[0].set_xlabel("true muon share of the charge"); ax[0].set_ylabel("removed (predicted muon) share"); ax[0].set_xlim(0, 1); ax[0].set_ylim(0, 1)
    ax[0].set_title("coincident events: removed vs true muon light", fontsize=10)
    E = np.linspace(0, 1, 21)
    for D, lab, c in ((single, f"single s = 0 ({len(single)})", "#f47230"), (coinc, f"coincident ({len(coinc)})", "#257de0")):
        ax[1].hist(D.q_in_mu_seg.clip(0, 1), E, weights=np.full(len(D), 1 / max(len(D), 1)), histtype="step", lw=2, color=c, label=lab)
    ax[1].set_yscale("log"); ax[1].set_xlim(0, 1); ax[1].set_xlabel("removed (predicted muon) share"); ax[1].set_ylabel("fraction of events")
    ax[1].set_title("removed share per event", fontsize=10)
    for x in ax:
        x.grid(color="#e5e5e5", lw=0.8); x.set_axisbelow(True); [x.spines[s].set_visible(False) for s in ("top", "right")]; x.legend(frameon=False, fontsize=9)
    fig.suptitle(f"MaskFormer on WhaT stage 3 {a.label}", fontsize=10); fig.tight_layout(); fig.savefig(a.out + ".png", dpi=130); print("wrote", a.out + ".md/.png")


if __name__ == "__main__":
    main()
