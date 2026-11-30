"""Self-test of pf_maskformer.py on synthetic events (seconds on a CPU; login node or the Mac).

  python maskformer/test_maskformer.py [--device cpu]

Synthetic event: a compact blob of nodes (a "cascade") and, in half of the events, a line of nodes whose times grow along
it at 0.3 m/ns (a "track") crossing it; a few nodes are shared between the two.  Checks
  1. assign(): the vectorised matching equals scipy's Hungarian algorithm, also with missing particles
  2. padding: the outputs of an event do not depend on the other events of its batch
  3. loss: finite, with gradients, for events of a single node and of one or two particles
  4. learning: 150 steps on 256 events lower the loss and get the particle content right for most of them
  5. scoring: score() / report() run on the predictions and their tables are consistent
  6. labels: the five flavour classes run through the model, the weighted loss and the scoring
"""
import argparse, os, sys
import numpy as np, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pf_maskformer as mf
from pf_nodes import F_NAMES


def synthetic(n, rng):
    """n events in the layout of load_split(): chunks for Events"""
    chunks = []
    for e in range(n):
        two = e % 2 == 0
        vtx = rng.uniform(-150, 150, 3)
        nc = rng.integers(3, 9); pc = vtx + rng.normal(0, 20, (nc, 3)); tc = 500 + np.linalg.norm(pc - vtx, axis=1) / 0.22 + rng.exponential(20, nc)
        qc = rng.exponential(3, nc) + 0.5; inc = np.zeros((nc, 2), np.float32); inc[:, 0] = 1
        u_c = rng.normal(size=3); u_c /= np.linalg.norm(u_c)
        pos, t, q = pc, tc, qc
        p_class, p_dir, p_logE = [0, -1], np.full((2, 3), np.nan), [np.log10(qc.sum() * 2), np.nan]; p_dir[0] = u_c
        if two:
            u = rng.normal(size=3); u /= np.linalg.norm(u)
            nt = rng.integers(4, 12); s = np.sort(rng.uniform(-300, 300, nt)); pt = vtx + s[:, None] * u + rng.normal(0, 8, (nt, 3))
            tt = 500 + s / 0.3 + rng.exponential(10, nt); qt = rng.exponential(2, nt) + 0.5
            it = np.zeros((nt, 2), np.float32); it[:, 1] = 1
            near = np.abs(s) < 40; it[near, 1] = 0.6; it[near, 0] = 0.4                    # nodes shared with the cascade
            pos, t, q, inc = np.vstack([pc, pt]), np.concatenate([tc, tt]), np.concatenate([qc, qt]), np.vstack([inc, it])
            p_class[1] = 1; p_dir[1] = u; p_logE[1] = np.log10(qt.sum() * 5)
        o = np.argsort(-q); pos, t, q, inc = pos[o], t[o], q[o], inc[o]
        feat = np.zeros((len(q), len(F_NAMES)), np.float32)
        feat[:, 0:3] = pos / 500; feat[:, 3:6] = (pos - (q @ pos) / q.sum()) / 200; feat[:, 6] = np.log1p(q); feat[:, 10] = (t - np.median(t)) / 1000
        pq = np.array([q @ inc[:, 0], q @ inc[:, 1]])
        chunks.append(dict(feat=feat, pos=pos.astype(np.float32), t=t.astype(np.float32), q=q.astype(np.float32), inc=inc,
                           p_class=np.array([p_class], np.int8), p_logE=np.array([p_logE], np.float32), p_dir=p_dir[None].astype(np.float32),
                           p_q=pq[None].astype(np.float32), p_npulse=np.array([[nc, len(q) - nc]], np.int32), event=np.array([e], np.int32),
                           truth_class=np.array([0 if two else 1], np.int8), E_vis_gev=np.array([10.0], np.float32), E_mu_gev=np.array([np.nan], np.float32),
                           n_hits=np.array([len(q)], np.int32), qtot=np.array([q.sum()], np.float32), n_nodes=np.array([len(q)]),
                           sample=np.array(["coinc" if two else "nue_cc"]), part=np.array(["0000"])))
    return mf.Events(chunks)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args(); dev = a.device
    torch.manual_seed(0); rng = np.random.default_rng(0)

    # 1. matching
    from scipy.optimize import linear_sum_assignment
    for P in (1, 2, 3):
        cost = torch.rand(200, 6, P); valid = torch.rand(200, P) > 0.3; valid[:, 0] |= ~valid.any(1)
        idx = mf.assign(cost, valid)
        for i in range(200):
            cols = np.flatnonzero(valid[i].numpy()); r, k = linear_sum_assignment(cost[i].numpy()[:, cols])
            best = cost[i].numpy()[r, cols[k]].sum(); mine = sum(float(cost[i, idx[i, p], p]) for p in cols)
            assert abs(best - mine) < 1e-6 and len(set(int(idx[i, p]) for p in cols)) == len(cols), (P, i, best, mine)
    print("1. matching equals scipy for 1, 2 and 3 particles, with missing ones")

    ev = synthetic(256, rng)
    cfg = dict(n_feat=len(F_NAMES), dim=64, enc_layers=2, dec_layers=2, heads=4, queries=5, dropout=0.0, R=0, feature_names=F_NAMES, classes=mf.TOPOLOGY)
    model = mf.PFMaskFormer(cfg).to(dev); mf.set_statistics(model, ev)

    # 2. padding invariance
    model.eval()
    with torch.no_grad():
        alone = model(ev.batch(np.array([3]), dev))[-1]; many = model(ev.batch(np.arange(0, 40), dev))[-1]
    n = alone["inc"].shape[-1]
    for k in ("cls", "logE", "dir"):
        assert torch.allclose(alone[k][0], many[k][3], atol=2e-4), k
    assert torch.allclose(alone["inc"][0], many["inc"][3][:, :n], atol=2e-4) and torch.allclose(alone["mask"][0], many["mask"][3][:, :n], atol=2e-3)
    print("2. the outputs of an event do not depend on the padding of its batch")

    rng2 = np.random.default_rng(1); idx = np.arange(0, 40)
    full = ev.batch(idx, dev); drop = ev.batch(idx, dev, node_drop=0.5, rng=rng2)
    n_full, n_drop = (~full["pad"]).sum(1), (~drop["pad"]).sum(1)
    assert (n_drop >= 1).all() and (n_drop <= n_full).all() and n_drop.sum() < 0.7 * n_full.sum() and torch.equal(drop["q"][:, 0], full["q"][:, 0])
    assert torch.allclose(drop["inc"].sum(1)[~drop["pad"]], torch.ones(int(n_drop.sum()), device=dev))
    with torch.no_grad():
        half = model(ev.batch(idx, dev), amp=True)[-1]                                    # bfloat16 autocast (the GPU setting)
    assert all(torch.isfinite(half[k]).all() for k in half) and (half["cls"].argmax(-1) == many["cls"].argmax(-1)).float().mean() > 0.9
    print("   node dropping keeps the hardest node and consistent targets; the bfloat16 autocast path runs")

    # 3. loss on edge cases: one node, one particle
    model.train()
    one = mf.subset(ev, np.array([1])); one.off = np.array([0, 1]); one.feat, one.pos, one.t, one.q, one.inc = (x[:1] for x in (one.feat, one.pos, one.t, one.q, one.inc))
    for case, data, idx in (("a single node", one, np.array([0])), ("one and two particles", ev, np.arange(8))):
        b = data.batch(idx, dev); loss, terms, _ = mf.criterion(model(b), b, model.cls_w)
        loss.backward()
        assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None), case
        model.zero_grad()
    print("3. finite loss and gradients for an event of one node and for events of one / two particles:", {k: round(v, 3) for k, v in terms.items()})

    # 4. learning
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    first = None
    for step in range(150):
        b = ev.batch(np.sort(rng.permutation(ev.n)[:64]), dev, node_drop=0.1, rng=rng)
        outs = model(b); loss, _, _ = mf.criterion(outs, b, model.cls_w)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        first = loss.item() if first is None else first
    model.eval()
    with torch.no_grad():
        b = ev.batch(np.arange(ev.n), dev); outs = model(b); last, _, _ = mf.criterion(outs, b, model.cls_w)
        right = float(mf.content_right(outs[-1], b).float().mean())
    assert float(last) < 0.5 * first and right > 0.8, (first, float(last), right)
    print(f"4. 150 steps: loss {first:.2f} -> {float(last):.2f}, particle content right in {100 * right:.0f} % of the events")

    # 5. scoring
    pr = mf.predict(model, ev, dev, False)
    O, E = mf.score(ev, pr, mf.TOPOLOGY)
    T = O[O.slot >= 0]; m = T[T.matched == 1]
    assert len(E) == ev.n and len(T) == int((ev.p_class >= 0).sum())
    for col in ("purity_soft", "eff_soft", "purity_hard", "eff_hard"):
        v = m[col].dropna(); assert ((v >= -1e-6) & (v <= 1 + 1e-6)).all(), col
    assert abs(E.content_right.mean() - right) < 1e-9
    txt = mf.report(O, E, mf.TOPOLOGY)
    print("5. scoring tables consistent;", txt.splitlines()[0])

    # 6. another label set: the five flavour classes of pf_nodes.py --labels flavour (code path only, nothing to learn here)
    from pf_nodes import LABELS
    fl = LABELS["flavour"]; ev5 = synthetic(64, rng)
    ev5.p_class = np.where(ev5.p_class == 0, rng.integers(0, 4, ev5.p_class.shape), np.where(ev5.p_class == 1, 4, -1)).astype(np.int8)
    m5 = mf.PFMaskFormer(dict(cfg, classes=fl)).to(dev); count = mf.set_statistics(m5, ev5, "inverse")
    b = ev5.batch(np.arange(ev5.n), dev); loss, _, _ = mf.criterion(m5(b), b, m5.cls_w); loss.backward()
    share = torch.as_tensor(count / count.sum(), dtype=torch.float32, device=dev)
    assert torch.isfinite(loss) and m5.cls_w.shape == (6,) and abs(float((m5.cls_w[:5] * share).sum()) - 1) < 1e-4
    O5, E5 = mf.score(ev5, mf.predict(m5, ev5, dev, False), fl); mf.report(O5, E5, fl)
    assert all(f"p_{c}" in O5 for c in fl)
    print("6. the flavour label set (5 classes + null) runs through the model, the loss with class weights and the scoring")
    print("all tests passed")


if __name__ == "__main__":
    main()
