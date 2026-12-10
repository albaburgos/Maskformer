"""L2 plan step 1 plot (2026-12-09): muon ('other' = cosmic-ray overlay) share of the light after the reco-truth matching.
  per event  s = q_oth_mc / (q_lep_mc + q_had_mc + q_oth_mc)   (MC charge of the event's matched pulses)
  per pulse  hit_frac[:, 2] of every SRT pulse with MC light (noise / unknown pulses = NaN rows, left out)
Series: each --npz glob with its --label (e.g. LI Level2 vs LI stage 3), as fractions of that series' events / pulses.
-> <out>.png + <out>.md (counts per bin)

  python share_hist.py --npz "l2/npz/*_part_*.npz" --label "LI Level2" --npz "run1/npz_li_test/*_part_*.npz" --label "LI stage 3" --out l2/share_hist
"""
import argparse, glob
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

COLORS = ["#257de0", "#f47230"]                      # categorical slots 1, 2 (fixed order)
EDGES = np.linspace(0, 1, 21)


def shares(pattern):
    ev, pu = [], []
    for f in sorted(glob.glob(pattern)):
        d = np.load(f, allow_pickle=False)
        t = d["q_lep_mc"] + d["q_had_mc"] + d["q_oth_mc"]; ev.append(np.where(t > 0, d["q_oth_mc"] / np.where(t > 0, t, 1), np.nan))
        h = d["hit_frac"]; ok = np.isfinite(h).all(1) & (h.sum(1) > 0); pu.append(h[ok, 2] / h[ok].sum(1))
    return np.concatenate(ev), np.concatenate(pu)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--npz", action="append", required=True); ap.add_argument("--label", action="append", required=True)
    ap.add_argument("--out", required=True); a = ap.parse_args()
    S = [(lab, *shares(p)) for p, lab in zip(a.npz, a.label)]
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#666666", "axes.labelcolor": "#191919", "xtick.color": "#666666", "ytick.color": "#666666"})
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    lines = [f"# Muon share of the light ({', '.join(a.label)})", ""]
    for j, (title, key) in enumerate([("per event: muon share s of the MC charge", 1), ("per pulse: muon share of the pulse (pulses with MC light)", 2)]):
        for i, srs in enumerate(S):
            x = srs[key]; x = x[np.isfinite(x)]
            # s = 0 and s = 1 exactly are the bulk -> their own bars at the edges, the open interval in 20 bins
            w = np.full(len(x), 1.0 / max(len(x), 1))
            ax[j].hist(x, EDGES, weights=w, histtype="step", lw=2, color=COLORS[i], label=f"{srs[0]} ({len(x):,} {'events' if key == 1 else 'pulses'})")
            lines += [f"## {srs[0]}, {'events' if key == 1 else 'pulses'}: n = {len(x):,}",
                      f"share = 0: {np.mean(x == 0):.1%}; 0 < share < 0.05: {np.mean((x > 0) & (x < 0.05)):.1%}; 0.05-0.5: {np.mean((x >= 0.05) & (x < 0.5)):.1%}; "
                      f"0.5-0.95: {np.mean((x >= 0.5) & (x < 0.95)):.1%}; >= 0.95: {np.mean(x >= 0.95):.1%}; = 1: {np.mean(x == 1):.1%}", ""]
        ax[j].set_yscale("log"); ax[j].set_xlim(0, 1); ax[j].set_xlabel("muon share"); ax[j].set_ylabel("fraction"); ax[j].set_title(title, fontsize=10, color="#191919")
        ax[j].grid(axis="y", color="#e5e5e5", lw=0.8); ax[j].set_axisbelow(True)
        for s in ("top", "right"): ax[j].spines[s].set_visible(False)
        ax[j].legend(frameon=False, fontsize=9, loc="upper center")
    fig.tight_layout(); fig.savefig(a.out + ".png", dpi=130); open(a.out + ".md", "w").write("\n".join(lines))
    print("\n".join(lines)); print("wrote", a.out + ".png")


if __name__ == "__main__":
    main()
