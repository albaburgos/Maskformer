"""Plots of the reco-truth pipeline.

  python plots.py pe     --dumps "<study>/dump/part_*.npz" --out <study>/pe_per_pulse.png   PE per MC pulse (pulses and charge)
  python plots.py share  --labels <study>/labels.npz --out <study>/share_hist.png           lepton share of the matched reco pulses,
                                                                                            and where the share comes from
  python plots.py curves <run dir> [<run dir> ...] --out <study>/train_curves.png           train / validation loss and validation
                                                                                            content right per epoch (log.txt)
"""
import argparse, glob, os, re
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"; BLUE, BLUE_L = "#257de0", "#9dc8f7"; SERIES = ["#257de0", "#f47230", "#00b894", "#6a4ce2"]
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2})


def tidy(ax, grid_axis="y"):
    ax.grid(axis=grid_axis, color=GRID, lw=0.8); ax.set_axisbelow(True); [ax.spines[k].set_visible(False) for k in ("top", "right")]


def label_bar(ax, x, y, txt): ax.annotate(txt, (x, y), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8, color=INK)


def plot_pe(a):
    ds = [np.load(p) for p in sorted(glob.glob(a.dumps))]
    n = np.concatenate([d["mc_pe_lep"] + d["mc_pe_had"] + d["mc_pe_oth"] for d in ds]); q = np.concatenate([d["mc_q"] for d in ds]); M = 20
    k = np.minimum(n, M + 1); x = np.arange(M + 2)
    fn, fq = 100 * np.bincount(k, minlength=M + 2) / len(n), 100 * np.bincount(k, q, minlength=M + 2) / q.sum()
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True)
    for ax, y, lab in [(axs[0], fn, "% of MC pulses"), (axs[1], fq, "% of MC pulse charge")]:
        ax.bar(x, np.where(y > 0, y, np.nan), width=0.8, color=BLUE, edgecolor="white"); ax.set_yscale("log"); ax.set_ylabel(lab)
        ax.set_xlabel("PE in pulse  (0 = afterpulse only)"); tidy(ax)
        ax.set_xticks([0, 1, 2, 3, 4, 5, 10, 15, M + 1]); ax.set_xticklabels(["0\n(AP)", "1", "2", "3", "4", "5", "10", "15", f">{M}"])
        for i in (0, 1, 2, M + 1): label_bar(ax, x[i], y[i], f"{y[i]:.1f}" if y[i] >= 1 else f"{y[i]:.2f}")
    fig.suptitle(f"PE per MC pulse ({sum(len(d['ev_run']) for d in ds)} events, {len(n) / 1e6:.2f} M pulses; PMTResponseSimulator)\n"
                 f"pulses with > 1 PE: {100 * np.mean(n > 1):.2f} % of pulses, {100 * q[n > 1].sum() / q.sum():.1f} % of charge", fontsize=10, color=INK)
    return fig


def plot_share(a):
    d = np.load(a.labels); sh, src, srt = d["share"], d["share_src"], d["rc_srt"].astype(bool)
    fin = np.isfinite(sh); s, ss = sh[fin], sh[fin & srt]; edges = np.linspace(0, 1, 11)
    cnt = lambda v: np.r_[np.sum(v == 0), np.histogram(v[(v > 0) & (v < 1)], edges)[0], np.sum(v == 1)]
    ca, cs_ = cnt(s), cnt(ss); x = np.r_[-0.1, (edges[:-1] + edges[1:]) / 2, 1.1]
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw={"width_ratios": [2.2, 1]}); ax = axs[0]
    ax.bar(x - 0.021, ca, width=0.04, color=BLUE, edgecolor="white", lw=0.5, label=f"all matched ({len(s):,})")
    ax.bar(x + 0.021, cs_, width=0.04, color=BLUE_L, edgecolor="white", lw=0.5, label=f"in SRTInIcePulses ({len(ss):,})")
    ax.set_yscale("log"); ax.set_ylabel("reco pulses"); ax.set_xlabel(f"{a.lepton} share  N_PE({a.lepton}) / (N_PE({a.lepton}) + N_PE({a.hadrons}))")
    ax.set_xticks(np.r_[-0.1, edges, 1.1]); ax.set_xticklabels([f"0\n({a.hadrons})"] + [f"{e:.1f}" for e in edges] + [f"1\n({a.lepton})"])
    ax.axvline(-0.025, color=GRID); ax.axvline(1.025, color=GRID)
    for xi, c in ((x[0], ca[0]), (x[-1], ca[-1])): label_bar(ax, xi - 0.021, c, f"{100 * c / max(len(s), 1):.1f} %")
    ax.text(0.5, 0.95, f"0 < share < 1: {ca[1:-1].sum():,} pulses ({100 * ca[1:-1].sum() / max(len(s), 1):.1f} %)", transform=ax.transAxes, ha="center", va="top", fontsize=9)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0.88), fontsize=9); tidy(ax); ax.set_title("share of the matched reco pulses", fontsize=10)
    ax = axs[1]; names, codes = ["PEs", "afterpulse\nparents", "cosmic light\nonly (NaN)", "not\nmatched"], [0, 1, 2, -1]
    nb = np.array([np.sum(src == c) for c in codes]); ax.bar(range(4), nb, color=[BLUE, BLUE, BLUE, "#c3c3c3"], width=0.6, edgecolor="white")
    ax.set_yscale("log"); ax.set_xticks(range(4)); ax.set_xticklabels(names, fontsize=9); ax.set_ylabel("reco pulses"); ax.set_ylim(top=max(nb.max(), 1) * 8)
    for i, v in enumerate(nb): label_bar(ax, i, max(v, 1), f"{v:,}\n{100 * v / len(src):.1f} %")
    tidy(ax); ax.set_title("share_src: where the share comes from", fontsize=10)
    fig.suptitle(f"reco pulses ({len(src):,}): MCPE -> MC pulse (PMTResponseSimulator) -> reco, meows windows", fontsize=10, color=INK)
    return fig


def plot_curves(a):
    pat = re.compile(r"epoch (\d+)/\d+\s+train loss ([\d.]+)\s+val loss ([\d.]+)\s+val content right ([\d.]+) %")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.4))
    for i, run in enumerate(a.runs):
        f = os.path.join(run, "log.txt")
        rows = [tuple(map(float, m.groups())) for m in map(pat.search, open(f)) if m] if os.path.exists(f) else []
        if not rows: print(run, "no epochs in log"); continue
        ep, tr, va, cr = map(np.array, zip(*rows)); name = os.path.basename(run.rstrip("/")).replace("run_", ""); c = SERIES[i % len(SERIES)]; b = int(np.argmin(va))
        ax1.plot(ep, tr, "--", color=c, lw=1.6, label=f"{name} train"); ax1.plot(ep, va, "-", color=c, lw=2, label=f"{name} val")
        ax1.plot(ep[b], va[b], "o", color=c, ms=8, mec="white", mew=2, zorder=5)
        ax1.annotate(f"best ep {int(ep[b])}: {va[b]:.2f}", (ep[b], va[b]), xytext=(6, 10 + 14 * i), textcoords="offset points", fontsize=8)
        ax2.plot(ep, cr, "-", color=c, lw=2, label=name); ax2.plot(ep[b], cr[b], "o", color=c, ms=8, mec="white", mew=2, zorder=5)
        ax2.annotate(f"{cr[b]:.1f} % at best ep", (ep[b], cr[b]), xytext=(6, -14 - 14 * i), textcoords="offset points", fontsize=8)
        print(f"{run}: {len(ep)} epochs, best val loss {va[b]:.3f} at epoch {int(ep[b])}, content right {cr[b]:.2f} %")
    for ax, yl in [(ax1, "loss"), (ax2, "val content right (%)")]:
        ax.set_xlabel("epoch"); ax.set_ylabel(yl); tidy(ax, "both"); ax.legend(frameon=False, fontsize=9)
    ax1.set_yscale("log"); ax1.set_title("train (dashed) / validation (solid) loss", fontsize=10); ax2.set_title("validation: events with the right object classes", fontsize=10)
    fig.suptitle(a.title or "MaskFormer segmentation on reco pulses (soft truth = matched share)", fontsize=10, color=INK)
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); sp = ap.add_subparsers(dest="what", required=True)
    p = sp.add_parser("pe"); p.add_argument("--dumps", required=True); p.add_argument("--out", required=True)
    p = sp.add_parser("share"); p.add_argument("--labels", required=True); p.add_argument("--out", required=True)
    p.add_argument("--lepton", default="track"); p.add_argument("--hadrons", default="cascade")
    p = sp.add_parser("curves"); p.add_argument("runs", nargs="+"); p.add_argument("--out", required=True); p.add_argument("--title", default="")
    a = ap.parse_args()
    fig = {"pe": plot_pe, "share": plot_share, "curves": plot_curves}[a.what](a)
    fig.tight_layout(); fig.savefig(a.out, dpi=150); print("wrote", a.out)


if __name__ == "__main__":
    main()
