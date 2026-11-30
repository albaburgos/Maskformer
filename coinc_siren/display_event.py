"""Event display of one SIREN numu CC + same-direction coincident muon event, pulses coloured by their true source
(blue = neutrino interaction, orange = coincident muon, grey = noise), from coinc_events.npz (20 events, L2 SRTInIcePulses).
Needs numpy and matplotlib only (pillow for the gif).

  python display_event.py --event 12                 # static: 3D view + the three projections + time histogram -> event_12.png
  python display_event.py --event 12 --animate       # time animation (pulses appear at their time) -> event_12.gif  (--mp4 needs ffmpeg)
  python display_event.py --list                     # the 20 events with their size, muon charge share and energies
  python display_event.py --event 12 --compare ft    # truth vs the MaskFormer segments (ft | scratch | zeroshot) -> event_12_ft.png
  python display_event.py --event 12 --compare ft --animate   # the same as a time animation -> event_12_ft.gif

Marker area = charge; the truth is drawn as lines: the coincident muon track (orange, through the vertex) and the neutrino
direction from the vertex (blue, the star).  Times are ns from the first pulse of the event; the interaction time is marked.
"""
import argparse, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
COLORS = {0: "#257de0", 1: "#f47230", 2: "#9c9c9c"}; NAMES = {0: "neutrino (mu + hadrons)", 1: "coincident muon", 2: "noise"}


def load(path):
    d = np.load(path); return d


def event(d, k):
    o = d["offsets"]; s = slice(int(o[k]), int(o[k + 1]))
    preds = {str(r): d[f"pred_{r}"][s].astype(int) for r in d["runs"]} if "runs" in d.files else {}
    accs = {str(r): float(d[f"acc_{r}"][k]) for r in d["runs"]} if "runs" in d.files else {}
    return dict(preds=preds, accs=accs, cluster=d["cluster"][s].astype(int) if "cluster" in d.files else None,xyz=d["hits"][s, :3].astype(float), t=d["hits"][s, 3].astype(float), q=d["hits"][s, 4].astype(float), par=d["hit_parent"][s].astype(int),
                vertex=d["vertex"][k], nu_dir=d["nu_dir"][k], mu_dir=d["mu_dir"][k], mu_x0=d["mu_x0"][k], E_nu=float(d["E_nu_gev"][k]),
                E_mu=float(d["E_mu_gev"][k]), t_int=-float(d["t_first_ns"][k]), source=str(d["source"][k]))


def track_points(x0, u, zlo=-650, zhi=650, lo=-700, hi=700):
    """two points of the line x0 + s u inside the detector box"""
    s = np.linspace(-3000, 3000, 2001); p = x0[None, :] + s[:, None] * u[None, :]
    ok = (p[:, 2] > zlo) & (p[:, 2] < zhi) & (np.abs(p[:, 0]) < hi) & (np.abs(p[:, 1]) < hi)
    return p[ok] if ok.any() else p[[1000, 1001]]


def draw_static(e, doms, out, title):
    import matplotlib.gridspec as gridspec
    fig = plt.figure(figsize=(14, 10)); gs = gridspec.GridSpec(3, 3, figure=fig, height_ratios=[1, 1, 0.55], width_ratios=[1, 1, 0.9])
    ax3 = fig.add_subplot(gs[0:2, 0:2], projection="3d")
    lo, hi = e["xyz"].min(0) - 80, e["xyz"].max(0) + 80; c = 0.5 * (lo + hi); half = max(0.5 * (hi - lo).max(), 150)
    box = [(c[k] - half, c[k] + half) for k in range(3)]
    inbox = np.all((doms > np.array([b[0] for b in box])) & (doms < np.array([b[1] for b in box])), 1)
    ax3.scatter(doms[inbox, 0], doms[inbox, 1], doms[inbox, 2], s=1, c="#bbbbbb", alpha=0.35, depthshade=False)
    size = 10 + 30 * np.sqrt(e["q"])
    for p in (2, 0, 1):
        m = e["par"] == p
        if m.any(): ax3.scatter(e["xyz"][m, 0], e["xyz"][m, 1], e["xyz"][m, 2], s=size[m], c=COLORS[p], alpha=0.85, edgecolors="white", linewidths=0.4, depthshade=False)
    mu = track_points(e["mu_x0"], e["mu_dir"], box[2][0], box[2][1], -2000, 2000); mu = mu[np.all([(mu[:, k] > box[k][0]) & (mu[:, k] < box[k][1]) for k in range(3)], 0)]
    nu = np.array([e["vertex"], e["vertex"] + half * e["nu_dir"]])
    if len(mu) > 1: ax3.plot(mu[:, 0], mu[:, 1], mu[:, 2], color=COLORS[1], lw=2, alpha=0.9)
    ax3.plot(nu[:, 0], nu[:, 1], nu[:, 2], color=COLORS[0], lw=2, alpha=0.9)
    ax3.scatter(*e["vertex"], marker="*", s=200, c=COLORS[0], edgecolors="black", zorder=10)
    ax3.set_xlim(*box[0]); ax3.set_ylim(*box[1]); ax3.set_zlim(*box[2]); ax3.set_xlabel("x (m)"); ax3.set_ylabel("y (m)"); ax3.set_zlabel("z (m)")
    ax3.view_init(elev=20, azim=-60)
    handles = [Line2D([], [], marker="o", ls="", color=COLORS[p], label=NAMES[p]) for p in (0, 1, 2)] + \
              [Line2D([], [], color=COLORS[1], lw=2, label="true muon track"), Line2D([], [], color=COLORS[0], lw=2, label="true neutrino direction from the vertex (star)")]
    ax3.legend(handles=handles, loc="upper left", fontsize=8, frameon=False)
    full_mu = track_points(e["mu_x0"], e["mu_dir"]); full_nu = np.array([e["vertex"], e["vertex"] + 400 * e["nu_dir"]])
    for r, (i, j), lab in zip((0, 1), [(0, 2), (1, 2)], [("x", "z"), ("y", "z")]):
        ax = fig.add_subplot(gs[r, 2]); ax.scatter(doms[:, i], doms[:, j], s=0.2, c="#dddddd")
        for p in (2, 0, 1):
            m = e["par"] == p
            if m.any(): ax.scatter(e["xyz"][m, i], e["xyz"][m, j], s=size[m] * 0.5, c=COLORS[p], alpha=0.85, edgecolors="white", linewidths=0.3)
        ax.plot(full_mu[:, i], full_mu[:, j], color=COLORS[1], lw=1.5); ax.plot(full_nu[:, i], full_nu[:, j], color=COLORS[0], lw=1.5)
        ax.scatter(e["vertex"][i], e["vertex"][j], marker="*", s=120, c=COLORS[0], edgecolors="black", zorder=10)
        ax.set_xlabel(f"{lab[0]} (m)"); ax.set_ylabel(f"{lab[1]} (m)"); ax.set_aspect("equal"); ax.set_xlim(-650, 650); ax.set_ylim(-650, 650)
        for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
    axt = fig.add_subplot(gs[2, :]); bins = np.linspace(0, e["t"].max() + 1, 60)
    axt.hist([e["t"][e["par"] == p] for p in (0, 1, 2)], bins, weights=[e["q"][e["par"] == p] for p in (0, 1, 2)], stacked=True, color=[COLORS[0], COLORS[1], COLORS[2]], label=[NAMES[0], NAMES[1], NAMES[2]])
    axt.axvline(e["t_int"], color="black", ls="--", lw=1); axt.text(e["t_int"], axt.get_ylim()[1] * 0.95, " neutrino interaction", fontsize=8, va="top")
    axt.set_xlabel("time from the first pulse (ns)"); axt.set_ylabel("charge (PE)"); axt.legend(fontsize=8, frameon=False, loc="upper right")
    for s_ in ("top", "right"): axt.spines[s_].set_visible(False)
    fig.suptitle(title, fontsize=10); fig.tight_layout(); fig.savefig(out, dpi=140); plt.close(fig); print("wrote", out)


def draw_animation(e, doms, out, title, frames=120, mp4=False):
    from matplotlib.animation import FuncAnimation, PillowWriter, FFMpegWriter
    fig = plt.figure(figsize=(8, 7)); ax = fig.add_subplot(projection="3d")
    ax.scatter(doms[:, 0], doms[:, 1], doms[:, 2], s=0.3, c="#cccccc", alpha=0.3, depthshade=False)
    mu = track_points(e["mu_x0"], e["mu_dir"]); ax.plot(mu[:, 0], mu[:, 1], mu[:, 2], color=COLORS[1], lw=1.5, alpha=0.5)
    nu = np.array([e["vertex"], e["vertex"] + 400 * e["nu_dir"]]); ax.plot(nu[:, 0], nu[:, 1], nu[:, 2], color=COLORS[0], lw=1.5, alpha=0.5)
    ax.scatter(*e["vertex"], marker="*", s=150, c=COLORS[0], edgecolors="black")
    ax.set_xlim(-600, 600); ax.set_ylim(-600, 600); ax.set_zlim(-600, 600); ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_zlabel("z (m)")
    ax.set_title(title, fontsize=9); size = 8 + 25 * np.sqrt(e["q"])
    scat = {p: ax.scatter([], [], [], s=[], c=COLORS[p], alpha=0.9, edgecolors="white", linewidths=0.4, depthshade=False) for p in (2, 0, 1)}
    clock = ax.text2D(0.02, 0.95, "", transform=ax.transAxes, fontsize=10)
    handles = [Line2D([], [], marker="o", ls="", color=COLORS[p], label=NAMES[p]) for p in (0, 1, 2)]; ax.legend(handles=handles, loc="upper right", fontsize=8, frameon=False)
    tmax = e["t"].max() * 1.05; ts = np.linspace(0, tmax, frames)

    def update(f):
        tnow = ts[f]
        for p, sc in scat.items():
            m = (e["par"] == p) & (e["t"] <= tnow)
            sc._offsets3d = (e["xyz"][m, 0], e["xyz"][m, 1], e["xyz"][m, 2]); sc.set_sizes(size[m])
        clock.set_text(f"t = {tnow:6.0f} ns   (interaction at {e['t_int']:.0f} ns)")
        ax.view_init(elev=20, azim=-60 + 60 * f / frames)
        return list(scat.values()) + [clock]
    anim = FuncAnimation(fig, update, frames=frames, interval=50, blit=False)
    if mp4: anim.save(out.replace(".gif", ".mp4"), writer=FFMpegWriter(fps=20), dpi=110); print("wrote", out.replace(".gif", ".mp4"))
    else: anim.save(out, writer=PillowWriter(fps=20), dpi=90); print("wrote", out)
    plt.close(fig)


def scatter_labels(ax, e, labels, size, three_d=True, idx=(0, 1, 2)):
    for p in (2, 0, 1):
        m = labels == p
        if not m.any(): continue
        if three_d: ax.scatter(e["xyz"][m, 0], e["xyz"][m, 1], e["xyz"][m, 2], s=size[m], c=COLORS[p], alpha=0.85, edgecolors="white", linewidths=0.4, depthshade=False)
        else: ax.scatter(e["xyz"][m, idx[0]], e["xyz"][m, idx[1]], s=size[m], c=COLORS[p], alpha=0.85, edgecolors="white", linewidths=0.3)


def event_box(e, doms):
    lo, hi = e["xyz"].min(0) - 80, e["xyz"].max(0) + 80; c = 0.5 * (lo + hi); half = max(0.5 * (hi - lo).max(), 150)
    box = [(c[k] - half, c[k] + half) for k in range(3)]
    inbox = np.all((doms > np.array([b[0] for b in box])) & (doms < np.array([b[1] for b in box])), 1)
    return box, half, inbox


def setup_3d(ax, e, doms, box, half, inbox, title):
    ax.scatter(doms[inbox, 0], doms[inbox, 1], doms[inbox, 2], s=1, c="#bbbbbb", alpha=0.35, depthshade=False)
    mu = track_points(e["mu_x0"], e["mu_dir"], box[2][0], box[2][1], -2000, 2000); mu = mu[np.all([(mu[:, k] > box[k][0]) & (mu[:, k] < box[k][1]) for k in range(3)], 0)]
    nu = np.array([e["vertex"], e["vertex"] + half * e["nu_dir"]])
    if len(mu) > 1: ax.plot(mu[:, 0], mu[:, 1], mu[:, 2], color=COLORS[1], lw=1.5, alpha=0.6)
    ax.plot(nu[:, 0], nu[:, 1], nu[:, 2], color=COLORS[0], lw=1.5, alpha=0.6); ax.scatter(*e["vertex"], marker="*", s=160, c=COLORS[0], edgecolors="black", zorder=10)
    ax.set_xlim(*box[0]); ax.set_ylim(*box[1]); ax.set_zlim(*box[2]); ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_zlabel("z (m)"); ax.view_init(elev=20, azim=-60)
    ax.set_title(title, fontsize=10)


def draw_compare(e, doms, out, title, run):
    import matplotlib.gridspec as gridspec
    pred = e["preds"][run]; phys = e["par"] < 2; q = e["q"]
    acc = np.sum(q[phys] * (pred[phys] == e["par"][phys])) / q[phys].sum()
    fig = plt.figure(figsize=(15, 9.5)); gs = gridspec.GridSpec(2, 3, figure=fig, height_ratios=[1.6, 0.7])
    box, half, inbox = event_box(e, doms); size = 10 + 30 * np.sqrt(q)
    axT = fig.add_subplot(gs[0, 0], projection="3d"); setup_3d(axT, e, doms, box, half, inbox, "TRUTH (source of the MC photons)"); scatter_labels(axT, e, e["par"], size)
    axR = fig.add_subplot(gs[0, 1], projection="3d"); setup_3d(axR, e, doms, box, half, inbox, f"RECONSTRUCTED ({run}): accuracy {100 * acc:.0f} % of the charge")
    scatter_labels(axR, e, pred, size)
    axM = fig.add_subplot(gs[0, 2], projection="3d"); setup_3d(axM, e, doms, box, half, inbox, "WRONG SEGMENT (red)")
    ok = phys & (pred == e["par"]); bad = phys & (pred != e["par"])
    axM.scatter(e["xyz"][ok, 0], e["xyz"][ok, 1], e["xyz"][ok, 2], s=size[ok] * 0.6, c="#cccccc", alpha=0.6, depthshade=False)
    axM.scatter(e["xyz"][bad, 0], e["xyz"][bad, 1], e["xyz"][bad, 2], s=size[bad], c="#ec4647", alpha=0.9, edgecolors="white", linewidths=0.4, depthshade=False)
    handles = [Line2D([], [], marker="o", ls="", color=COLORS[p], label=NAMES[p]) for p in (0, 1)] + [Line2D([], [], marker="o", ls="", color=COLORS[2], label="noise (truth) / none (reco)"),
               Line2D([], [], color=COLORS[1], lw=2, label="true muon track"), Line2D([], [], color=COLORS[0], lw=2, label="true neutrino direction (star = vertex)")]
    axT.legend(handles=handles, loc="upper left", fontsize=7, frameon=False)
    bins = np.linspace(0, e["t"].max() + 1, 60)
    for col, lab, labels in ((0, "truth", e["par"]), (1, f"reconstructed ({run})", pred)):
        ax = fig.add_subplot(gs[1, col])
        ax.hist([e["t"][labels == p] for p in (0, 1, 2)], bins, weights=[q[labels == p] for p in (0, 1, 2)], stacked=True, color=[COLORS[0], COLORS[1], COLORS[2]])
        ax.axvline(e["t_int"], color="black", ls="--", lw=1); ax.set_xlabel("time from the first pulse (ns)"); ax.set_ylabel("charge (PE)"); ax.set_title(lab, fontsize=9)
        for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
    ax = fig.add_subplot(gs[1, 2])
    C = np.array([[q[(e["par"] == t) & (pred == s)].sum() for s in range(3)] for t in range(3)]); Cn = 100 * C / np.maximum(C.sum(1, keepdims=True), 1e-9)
    ax.imshow(Cn, cmap="Blues", vmin=0, vmax=100)
    for t in range(3):
        for s_ in range(3): ax.text(s_, t, f"{Cn[t, s_]:.0f} %\n{C[t, s_]:.0f} PE", ha="center", va="center", fontsize=8, color="white" if Cn[t, s_] > 55 else "black")
    ax.set_xticks(range(3)); ax.set_xticklabels(["neutrino seg.", "muon seg.", "none"], fontsize=8); ax.set_yticks(range(3)); ax.set_yticklabels(["true neutrino", "true muon", "noise"], fontsize=8)
    ax.set_xlabel("reconstructed"); ax.set_title("charge of each true source in each segment (row %)", fontsize=9)
    fig.suptitle(title, fontsize=10); fig.tight_layout(); fig.savefig(out, dpi=140); plt.close(fig); print("wrote", out)


def draw_compare_animation(e, doms, out, title, run, frames=120, mp4=False):
    from matplotlib.animation import FuncAnimation, PillowWriter, FFMpegWriter
    pred = e["preds"][run]; q = e["q"]; size = 10 + 30 * np.sqrt(q); box, half, inbox = event_box(e, doms)
    fig = plt.figure(figsize=(14, 6.5)); axes = [fig.add_subplot(1, 2, k + 1, projection="3d") for k in range(2)]
    setup_3d(axes[0], e, doms, box, half, inbox, "TRUTH"); setup_3d(axes[1], e, doms, box, half, inbox, f"RECONSTRUCTED ({run}), pulse accuracy {100 * e['accs'][run]:.0f} %")
    scat = [{p: ax.scatter([], [], [], s=[], c=COLORS[p], alpha=0.9, edgecolors="white", linewidths=0.4, depthshade=False) for p in (2, 0, 1)} for ax in axes]
    clock = axes[0].text2D(0.02, 0.95, "", transform=axes[0].transAxes, fontsize=10)
    handles = [Line2D([], [], marker="o", ls="", color=COLORS[p], label=NAMES[p]) for p in (0, 1, 2)]; axes[0].legend(handles=handles, loc="upper right", fontsize=8, frameon=False)
    tmax = e["t"].max() * 1.05; ts = np.linspace(0, tmax, frames); labels = [e["par"], pred]

    def update(f):
        tnow = ts[f]
        for k in range(2):
            for p, sc in scat[k].items():
                m = (labels[k] == p) & (e["t"] <= tnow); sc._offsets3d = (e["xyz"][m, 0], e["xyz"][m, 1], e["xyz"][m, 2]); sc.set_sizes(size[m])
            axes[k].view_init(elev=20, azim=-60 + 60 * f / frames)
        clock.set_text(f"t = {tnow:6.0f} ns   (interaction at {e['t_int']:.0f} ns)")
        return [s for d in scat for s in d.values()] + [clock]
    fig.suptitle(title, fontsize=9)
    anim = FuncAnimation(fig, update, frames=frames, interval=50, blit=False)
    if mp4: anim.save(out.replace(".gif", ".mp4"), writer=FFMpegWriter(fps=20), dpi=110); print("wrote", out.replace(".gif", ".mp4"))
    else: anim.save(out, writer=PillowWriter(fps=20), dpi=80); print("wrote", out)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--npz", default=os.path.join(HERE, "coinc_events.npz")); ap.add_argument("--doms", default=os.path.join(HERE, "doms_xyz.npy"))
    ap.add_argument("--event", type=int, default=12); ap.add_argument("--animate", action="store_true"); ap.add_argument("--mp4", action="store_true")
    ap.add_argument("--frames", type=int, default=120); ap.add_argument("--list", action="store_true"); ap.add_argument("--out", default=None)
    ap.add_argument("--compare", default=None, choices=["ft", "scratch", "zeroshot"], help="truth vs the reconstructed segments of this model")
    a = ap.parse_args(); d = load(a.npz); doms = np.load(a.doms)
    if a.list:
        for k in range(len(d["offsets"]) - 1):
            e = event(d, k); qn, qm = e["q"][e["par"] == 0].sum(), e["q"][e["par"] == 1].sum()
            accs = "  ".join(f"acc {r} {v:.2f}" for r, v in e["accs"].items())
            print(f"{k:2d}  {len(e['t']):4d} pulses  muon charge share {qm / (qn + qm):.2f}  E_nu {e['E_nu']:6.0f} GeV  E_mu {e['E_mu']:6.0f} GeV  cos(zen) {e['mu_dir'][2]:+.2f}  {accs}  {e['source']}")
        return
    e = event(d, a.event); qn, qm = e["q"][e["par"] == 0].sum(), e["q"][e["par"] == 1].sum()
    title = (f"event {a.event} ({e['source']}): E_nu {e['E_nu']:.0f} GeV, coincident muon {e['E_mu']:.0f} GeV at the detector\n"
             f"{len(e['t'])} pulses, charge neutrino {qn:.0f} / muon {qm:.0f} / noise {e['q'][e['par'] == 2].sum():.0f} PE")
    suffix = f"_{a.compare}" if a.compare else ""
    out = a.out or os.path.join(HERE, f"event_{a.event}{suffix}" + (".gif" if a.animate else ".png"))
    if a.compare and a.compare not in e["preds"]: raise SystemExit("this npz has no reconstructed labels; re-export with export_display_events.py")
    if a.compare and a.animate: draw_compare_animation(e, doms, out, title, a.compare, a.frames, a.mp4)
    elif a.compare: draw_compare(e, doms, out, title, a.compare)
    elif a.animate: draw_animation(e, doms, out, title, a.frames, a.mp4)
    else: draw_static(e, doms, out, title)


if __name__ == "__main__":
    main()
