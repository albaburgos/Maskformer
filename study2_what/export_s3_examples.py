"""Export for the Mac (2026-12-10): two WhaT stage-3 LI example events (truth vs MaskFormer reco, per pulse) + summary plots.

  good : coincident event (true muon share s in 0.2-0.4), muon object found, neutrino kept, removed share within 0.02 of truth
  fail : muon carries most of the light (s >= 0.6) and no neutrino object is predicted
Per event: <tag>_pulses.csv (per pulse: DOM, x y z t q, true / predicted neutrino & muon share, predicted owner), <tag>_event.json
(ids, MC truth, predicted objects), <tag>_display.png.
Summary: confusion_efficiency.png/.csv (true particle -> predicted class or missed, row % = efficiency),
confusion_nobjects.png/.csv (true vs predicted number of objects and content), training_curves.png/.csv, summary.md.

  python export_s3_examples.py --out l2/export_s3
"""
import argparse, json, os, re
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

L2 = "/n/home02/aburgosmondejar/IceCube/Antikt/WhaT/l2"
S3RUN, S3NPZ = f"{L2}/s3/mf_nodes_R5_li/l2_scratch", f"{L2}/s3/npz_li"
HORUN = f"{L2}/mf_nodes_R5_li/run_scratch"
SRC = ["neutrino", "muon"]


def load_s3():
    M = pd.read_csv(f"{S3RUN}/seg_multiplicity.csv", dtype={"part": str})
    P = np.load(f"{S3RUN}/seg_pulses.npz")
    assert len(P["event"]) == len(M) and (P["event"] == M.event.to_numpy()).all() and (P["part"] == M.part.to_numpy()).all()
    M["row"] = np.arange(len(M)); s = np.zeros(len(M))
    for (smp, p), g in M.groupby(["sample", "part"]):
        d = np.load(f"{S3NPZ}/{smp}_part_{p}.npz"); t = d["q_lep_mc"] + d["q_had_mc"] + d["q_oth_mc"]
        s[g.index] = np.where(t > 0, d["q_oth_mc"] / np.where(t > 0, t, 1), 0.0)[g.event.to_numpy()]
    M["s"] = s
    O = pd.read_csv(f"{S3RUN}/test_objects.csv", dtype={"part": str})
    return M, P, O


def pick(M, O):
    obj = O[(O.true == "muon") & (O.matched == 1)].set_index(["sample", "part", "event"])
    G = M[(M.s >= 0.2) & (M.s < 0.4) & (M.n_pred_muon == 1) & (M.n_pred_neutrino == 1)
          & ((M.q_in_mu_seg - M.true_mu_share).abs() < 0.02) & M.n_pulses.between(80, 400)].copy()
    key = list(zip(G["sample"], G.part, G.event))
    G["mu_pe"] = [min(obj.loc[k, "purity_soft"].min(), obj.loc[k, "eff_soft"].min()) if k in obj.index else 0 for k in key]
    good = G.sort_values(["mu_pe", "n_pulses"], ascending=False).iloc[0]
    F = M[(M.s >= 0.6) & (M.n_pred_neutrino == 0)].copy()
    F["q_nu_true"] = (1 - F.true_mu_share) * F.n_pulses          # proxy: rank by the most neutrino light lost
    fail = F.sort_values("q_nu_true", ascending=False).iloc[0]
    return good, fail, len(G), len(F)


def export_event(tag, r, P, O, out):
    d = np.load(f"{S3NPZ}/{r['sample']}_part_{r.part}.npz"); e = int(r.event)
    a, b = d["offsets"][e], d["offsets"][e + 1]; h = d["hits"][a:b]; dom = d["hit_dom"][a:b]
    pa, pb = P["offsets"][r.row], P["offsets"][r.row + 1]
    assert pb - pa == b - a and (P["dom"][pa:pb] == dom).all() and np.allclose(P["q"][pa:pb], h[:, 4])
    tf, pf, own = P["truth_frac"][pa:pb], P["pred_frac"][pa:pb], P["pred_owner"][pa:pb]
    names = np.array(SRC + ["none"])
    T = pd.DataFrame({"pulse": np.arange(b - a), "dom": dom, "string": dom // 60 + 1, "om": dom % 60 + 1,
                      "x_m": h[:, 0], "y_m": h[:, 1], "z_m": h[:, 2], "t_ns": h[:, 3], "q_pe": h[:, 4],
                      "true_nu_share": tf[:, 0], "true_mu_share": tf[:, 1], "noise": np.isnan(tf[:, 0]).astype(int),
                      "pred_nu_share": pf[:, 0], "pred_mu_share": pf[:, 1], "pred_owner": names[own], "cluster": P["node"][pa:pb]})
    T.to_csv(f"{out}/{tag}_pulses.csv", index=False, float_format="%.4f")
    v = lambda k: d[k][e].tolist()
    objs = O[(O["sample"] == r["sample"]) & (O.part == r.part) & (O.event == e)]
    cols = ["slot", "true", "pred", "matched", "p_neutrino", "p_muon", "p_null", "q_true", "q_pred", "purity_soft", "eff_soft",
            "E_pred_gev", "logE_true", "dir_x", "dir_y", "dir_z", "angle_deg", "angle_other_deg", "true_opening_deg"]
    J = {"tag": tag, "ids": {"sample": r["sample"], "part": r.part, "event_in_part": e, "run": v("run"), "event_id": v("event_id"),
                             "sub_event_id": v("sub_event_id"), "m1_parquet": str(d["m1_file"][e]), "orig_stem": str(d["orig_stem"][e]),
                             "orig_event": v("orig_event")},
         "truth": {"nu_pdg": v("nu_pdg"), "interaction": v("interaction"), "E_nu_gev": v("E_nu_gev"), "E_vis_gev": v("E_vis_gev"),
                   "E_lep_gev": v("E_lep_gev"), "lep_dir": v("lep_dir"), "E_had_gev": v("E_had_gev"), "had_dir": v("had_dir"),
                   "E_coinc_muon_gev": v("E_oth_gev"), "coinc_muon_dir": v("oth_dir"), "vertex_m": v("vertex"), "nu_dir": v("nu_dir"),
                   "q_mc_pe": {"lepton": v("q_lep_mc"), "hadrons": v("q_had_mc"), "coinc_muon": v("q_oth_mc")},
                   "muon_share_s_mc": float(r.s), "muon_share_of_reco_charge": float(r.true_mu_share)},
         "reco": {"n_pulses": int(b - a), "qtot_pe": float(h[:, 4].sum()), "n_pred_neutrino": int(r.n_pred_neutrino),
                  "n_pred_muon": int(r.n_pred_muon), "removed_share_pred_muon": float(r.q_in_mu_seg),
                  "objects": json.loads(objs[cols].to_json(orient="records"))},
         "notes": "x y z in IceCube coordinates (m), t = time since first pulse (ns); dirs are unit vectors of the particle direction of travel; "
                  "true_*_share per pulse = share of the pulse's MC light (NaN = noise pulse); pred_*_share = MaskFormer soft mask; "
                  "pred_owner = argmax object (none = null query)."}
    json.dump(J, open(f"{out}/{tag}_event.json", "w"), indent=1)

    fig, ax = plt.subplots(2, 2, figsize=(11, 8.5))
    sz = 8 + 60 * np.sqrt(h[:, 4] / h[:, 4].max())
    for i, (col, lab) in enumerate((("true_mu_share", "TRUE"), ("pred_mu_share", "PREDICTED"))):
        c = T[col].fillna(-1).to_numpy(); noise = c < 0
        for j, (xk, yk) in enumerate((("x_m", "y_m"), ("t_ns", "z_m"))):
            x = ax[i, j]
            x.scatter(T[xk][noise], T[yk][noise], s=sz[noise], c="#c3c3c3", lw=0, label="noise")
            sc = x.scatter(T[xk][~noise], T[yk][~noise], s=sz[~noise], c=c[~noise], cmap="coolwarm", vmin=0, vmax=1, lw=0, alpha=0.85)
            x.set_xlabel({"x_m": "x / m", "t_ns": "t / ns"}[xk]); x.set_ylabel({"y_m": "y / m", "z_m": "z / m"}[yk])
            x.set_title(f"{lab} muon share per pulse ({'top view' if j == 0 else 'z vs time'})", fontsize=10)
            x.grid(color="#e5e5e5", lw=0.8); x.set_axisbelow(True)
        fig.colorbar(sc, ax=ax[i, 1], label="muon share (0 = neutrino, 1 = muon)")
    fig.suptitle(f"{tag}: {r['sample']} part {r.part} event {e} | run {v('run')} evt {v('event_id')} | true muon share s = {r.s:.2f}, "
                 f"removed {r.q_in_mu_seg:.2f} | pred: {int(r.n_pred_neutrino)} neutrino, {int(r.n_pred_muon)} muon", fontsize=10)
    fig.tight_layout(); fig.savefig(f"{out}/{tag}_display.png", dpi=120); plt.close(fig)
    return J


def mdtab(C):
    h = "| " + " | ".join([C.index.name or ""] + [str(c) for c in C.columns]) + " |"
    return "\n".join([h, "|" + "---|" * (C.shape[1] + 1)] + ["| " + " | ".join([str(i)] + [f"{x:.1f}" for x in r]) + " |" for i, r in zip(C.index, C.to_numpy())])


def heat(ax, C, title, fmt="{:.1f}"):
    ax.imshow(C.to_numpy(), cmap="Blues", vmin=0, vmax=100)
    ax.set_xticks(range(C.shape[1])); ax.set_xticklabels(C.columns, rotation=30, ha="right"); ax.set_yticks(range(C.shape[0])); ax.set_yticklabels(C.index)
    for i in range(C.shape[0]):
        for j in range(C.shape[1]):
            ax.text(j, i, fmt.format(C.iat[i, j]), ha="center", va="center", fontsize=8, color="white" if C.iat[i, j] > 60 else "black")
    ax.set_xlabel(C.columns.name); ax.set_ylabel(C.index.name); ax.set_title(title, fontsize=10)


def rowpct(D, r, c):
    X = pd.crosstab(D[r], D[c]); n = X.sum(axis=1); X = 100 * X.div(n, axis=0); X.index = [f"{i} (n={n[i]})" for i in X.index]
    X.index.name, X.columns.name = f"true {r}", f"predicted {c}"; return X


def confusions(out):
    sets = {"stage-3 LI (Alex v7 parquet)": S3RUN, "LI Level2 holdout test": HORUN}
    fe, fn = plt.subplots(1, 2, figsize=(12, 4.2)), plt.subplots(2, 2, figsize=(13, 8.5))
    md = []
    for k, (name, run) in enumerate(sets.items()):
        O = pd.read_csv(f"{run}/test_objects.csv", dtype={"part": str}); O = O[O.true.isin(SRC)].copy()
        O["predicted"] = np.where(O.matched == 1, O.pred, "missed"); O = O.rename(columns={"true": "particle"})
        C = rowpct(O, "particle", "predicted")[[c for c in ["neutrino", "muon", "missed"] if c in set(O.predicted)]]
        heat(fe[1][k], C, f"{name}: object efficiency (row %)"); C.to_csv(f"{out}/confusion_efficiency_{'s3' if k == 0 else 'holdout'}.csv")
        E = pd.read_csv(f"{run}/test_events.csv", dtype={"part": str})
        N = rowpct(E.assign(objects=E.n_true, objects_pred=E.n_pfo), "objects", "objects_pred")
        heat(fn[1][0, k], N, f"{name}: number of objects (row %)")
        top = E.pred_content.value_counts(); keep = top[top / len(E) >= 0.005].index
        E["pc"] = np.where(E.pred_content.isin(keep), E.pred_content, "other")
        Cc = rowpct(E.assign(content=E.true_content, content_pred=E.pc), "content", "content_pred")
        heat(fn[1][1, k], Cc, f"{name}: particle content (row %)")
        tag = "s3" if k == 0 else "holdout"; N.to_csv(f"{out}/confusion_nobjects_{tag}.csv"); Cc.to_csv(f"{out}/confusion_content_{tag}.csv")
        md += [f"### {name}", "", "Object efficiency (row %, true particle -> matched predicted class or missed):", "", mdtab(C), "",
               "Number of objects (row %):", "", mdtab(N), "", "Particle content (row %):", "", mdtab(Cc), "",
               f"content exactly right: {100 * E.content_right.mean():.1f} % of {len(E)} events", ""]
    for f, name in ((fe[0], "confusion_efficiency"), (fn[0], "confusion_nobjects")):
        f.tight_layout(); f.savefig(f"{out}/{name}.png", dpi=130); plt.close(f)
    return md


def curves(out):
    rows = []
    for ln in open(f"{HORUN}/log.txt"):
        if not ln.startswith("epoch"): continue
        r = {"epoch": int(re.match(r"epoch (\d+)", ln).group(1))}
        r.update({k.replace(" ", "_"): float(v) for k, v in re.findall(r"(train loss|val loss|val content right|bce|dice|cls|inc|reg_E|reg_dir|lr) ([\d.e+-]+)", ln)})
        rows.append(r)
    C = pd.DataFrame(rows); C.to_csv(f"{out}/training_curves.csv", index=False); b = C.loc[C.val_loss.idxmin()]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    ax[0].plot(C.epoch, C.train_loss, color="#257de0", label="train"); ax[0].plot(C.epoch, C.val_loss, color="#f47230", label="val")
    ax[0].set_ylabel("total loss"); ax[0].set_ylim(C.val_loss.min() - 1, C.val_loss.iloc[1] + 1)
    for k, c in zip(["bce", "dice", "cls", "inc", "reg_E", "reg_dir"], ["#257de0", "#f47230", "#2ca02c", "#9467bd", "#8c564b", "#e377c2"]):
        ax[1].plot(C.epoch, C[k], color=c, label=k)
    ax[1].set_ylabel("val loss terms (unweighted)"); ax[1].set_yscale("log")
    ax[2].plot(C.epoch, C.val_content_right, color="#257de0"); ax[2].set_ylabel("val content right / %")
    for x in ax:
        x.axvline(b.epoch, color="#999999", ls="--", lw=1); x.set_xlabel("epoch"); x.grid(color="#e5e5e5", lw=0.8); x.set_axisbelow(True)
        [x.spines[s].set_visible(False) for s in ("top", "right")]
        if x is not ax[2]: x.legend(frameon=False, fontsize=8)
    fig.suptitle(f"MaskFormer trained on LI Level2 (job 855791): best epoch {int(b.epoch)} val loss {b.val_loss:.3f} (dashed), early stop at {int(C.epoch.max())}", fontsize=10)
    fig.tight_layout(); fig.savefig(f"{out}/training_curves.png", dpi=130); plt.close(fig)
    return b, int(C.epoch.max())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("--out", required=True)
    out = ap.parse_args().out; os.makedirs(out, exist_ok=True)
    M, P, O = load_s3(); good, fail, ng, nf = pick(M, O)
    Jg, Jf = export_event("good_coinc", good, P, O, out), export_event("fail_mu_dominant", fail, P, O, out)
    md = confusions(out); b, last = curves(out)
    S = ["# WhaT stage-3 MaskFormer export (2026-12-10)", "",
         f"Model: trained on LI Level2 (job 855791), best epoch {int(b.epoch)} (val loss {b.val_loss:.3f}), early stop after epoch {last}.", "",
         "## Example events", "",
         f"- good_coinc: picked from {ng} coincident events with s 0.2-0.4, 1 muon + 1 neutrino object, removed share within 0.02 (highest muon purity/eff). "
         f"s = {good.s:.3f}, removed {good.q_in_mu_seg:.3f}, run {Jg['ids']['run']} event {Jg['ids']['event_id']}.",
         f"- fail_mu_dominant: one of {nf} events with s >= 0.6 and no neutrino object (largest neutrino light). s = {fail.s:.3f}, removed {fail.q_in_mu_seg:.3f}, "
         f"pred {int(fail.n_pred_neutrino)} neutrino / {int(fail.n_pred_muon)} muon, run {Jf['ids']['run']} event {Jf['ids']['event_id']}.", "",
         "## Confusion matrices", ""] + md + ["Stage-3 removal per muon-share bin: s3_report.md / s3_report.png."]
    open(f"{out}/summary.md", "w").write("\n".join(S)); print("\n".join(S))


if __name__ == "__main__":
    main()
