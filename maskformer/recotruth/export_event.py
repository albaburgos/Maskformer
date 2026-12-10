"""Export one test event of a reco-truth run for an event display, and gather the summary files of the run in <study>/summary/.

  python export_event.py --study <study dir> [--R 5] [--tag scratch] [--event PART:EVENT]

Default event: both objects identified, track light share 0.4-0.6, 80-250 pulses, overlap closest to the median of those events.
  summary/event_<part>_<event>_pulses.csv   per pulse: x y z [m], t [ns from the first pulse], q [PE], dom, node, true / predicted
                                            track share, predicted owner
  summary/event_<part>_<event>_truth.json   event truth, scores, predicted objects
  and copies of report.md, the plots, seg_report.txt, test_report.txt, seg_events.csv, seg_multiplicity.csv, log.txt
"""
import argparse, csv, json, os, shutil, numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--study", required=True); ap.add_argument("--R", default="5"); ap.add_argument("--tag", default="scratch")
    ap.add_argument("--event", default=""); a = ap.parse_args()
    st = os.path.realpath(a.study); run = os.path.join(st, f"mf_nodes_R{a.R}", f"run_{a.tag}"); out = os.path.join(st, "summary")
    os.makedirs(out, exist_ok=True)
    s = np.load(os.path.join(run, "seg_pulses.npz")); src = [str(x) for x in s["sources"]]; it = src.index("track")
    with open(os.path.join(run, "seg_events.csv")) as f: ev = list(csv.DictReader(f))
    if a.event:
        part, e = a.event.split(":"); row = next(r for r in ev if r["part"] == part and int(r["event"]) == int(e))
    else:
        c = [r for r in ev if r["identified_soft_cascade"] == "1.0000" and r["identified_soft_track"] == "1.0000"
             and 80 <= int(r["n_pulses"]) <= 250 and 0.4 <= float(r["q_track"]) / (float(r["q_track"]) + float(r["q_cascade"])) <= 0.6]
        if not c: raise SystemExit("no event passes the default choice: give --event PART:EVENT")
        med = np.median([float(r["overlap_q"]) for r in c]); row = min(c, key=lambda r: abs(float(r["overlap_q"]) - med))
    part, e = row["part"], int(row["event"])
    i = int(np.flatnonzero((s["part"] == part) & (s["event"] == e))[0]); lo, hi = s["offsets"][i], s["offsets"][i + 1]
    d = np.load(os.path.join(st, "npz", f"numu_lh_part_{part}.npz")); a0, b0 = d["offsets"][e], d["offsets"][e + 1]
    h, fr = d["hits"][a0:b0], d["hit_frac"][a0:b0]
    assert b0 - a0 == hi - lo and np.allclose(h[:, 4], s["q"][lo:hi]), "pulse order mismatch between npz and seg_pulses"
    tt, pt = s["truth_frac"][lo:hi, it], s["pred_frac"][lo:hi, it]
    assert np.allclose(np.nan_to_num(fr[:, 0]), np.nan_to_num(tt), atol=1e-4), "track column mismatch"
    tag = f"event_{part}_{e}"
    with open(os.path.join(out, f"{tag}_pulses.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["x_m", "y_m", "z_m", "t_ns", "q_pe", "dom", "node", "true_track_share", "pred_track_share", "pred_owner"])
        for k in range(hi - lo):
            w.writerow([*(f"{v:.2f}" for v in h[k, :3]), f"{h[k, 3]:.1f}", f"{h[k, 4]:.3f}", int(s["dom"][lo + k]), int(s["node"][lo + k]),
                        "" if np.isnan(tt[k]) else f"{tt[k]:.4f}", f"{pt[k]:.4f}", src[s["pred_owner"][lo + k]] if s["pred_owner"][lo + k] < len(src) else "none"])
    objs = []
    p = os.path.join(run, "test_objects.csv")
    if os.path.exists(p):
        with open(p) as f: objs = [r for r in csv.DictReader(f) if r.get("part") == part and int(r.get("event", -1)) == e]
    v = lambda k: d[k][e].tolist()
    truth = dict(run=run, part=part, event=e, run_id=int(d["run"][e]), event_id=int(d["event_id"][e]), E_nu_gev=float(d["E_nu_gev"][e]),
                 E_lep_gev=float(d["E_lep_gev"][e]), E_had_gev=float(d["E_had_gev"][e]), vertex_m=v("vertex"), nu_dir=v("nu_dir"),
                 lep_dir=v("lep_dir"), had_dir=v("had_dir"), zenith_deg=float(d["zenith_deg"][e]),
                 time_note="t_ns in the pulses csv is relative to the first pulse; vertex time nu_time is in detector time",
                 nu_time_ns=float(d["nu_time"][e]), scores={k: row[k] for k in ("n_pulses", "q_cascade", "q_track", "acc_q", "overlap_q",
                 "overlap_ceiling_q", "purity_soft_cascade", "eff_soft_cascade", "purity_soft_track", "eff_soft_track",
                 "n_pred_cascade", "n_pred_track")}, predicted_objects=objs)
    with open(os.path.join(out, f"{tag}_truth.json"), "w") as f: json.dump(truth, f, indent=1)
    for src_f in ("report.md", "share_hist.png", "pe_per_pulse.png", f"train_curves_{a.tag}.png"):
        if os.path.exists(os.path.join(st, src_f)): shutil.copy2(os.path.join(st, src_f), out)
    for src_f in ("seg_report.txt", "test_report.txt", "seg_events.csv", "seg_multiplicity.csv", "log.txt"):
        if os.path.exists(os.path.join(run, src_f)): shutil.copy2(os.path.join(run, src_f), out)
    print(f"event {part}:{e}: {hi - lo} pulses, E_nu {truth['E_nu_gev']:.0f} GeV, overlap {row['overlap_q']}, -> {out}")
    print("\n".join(sorted(os.listdir(out))))


if __name__ == "__main__":
    main()
