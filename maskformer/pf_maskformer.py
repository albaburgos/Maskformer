"""MaskFormer particle flow for IceCube events: mask classification on the nodes of pf_nodes.py (PyTorch).

  python pf_maskformer.py train --nodes <study>/mf_nodes_R5 --tag scratch [--holdout 5] [--epochs 100] [--init CKPT --lr 5e-5]
  python pf_maskformer.py eval  --run <run dir> --nodes <node dir> [--holdout 0]

The method is GLOW (Kobylianskii et al., arXiv:2508.20092; code hepattn, experiments/clic): MaskFormer (arXiv:2107.06278) with the
masked attention of Mask2Former (arXiv:2112.01527) and the incidence matrix of HGPflow (arXiv:2410.23236).  The model returns a set
of particles per event, each with
    class        one of the classes of the node files, or "no particle"
    incidence    its share of the charge of every node (the shares of a node sum to 1 over the queries, so charge is conserved)
    mask         the nodes it touches at all (used for the masked attention)
    energy       log10 E / GeV
    direction    unit vector along the direction of travel

Model (GLOW values in brackets where they differ)
  nodes -> Dense(F + 48 Fourier features of the position -> dim) -> ENC_LAYERS self-attention layers (dim 256, 6 layers, 8 heads [16])
  N_QUERIES learned particle queries (8) [150] -> DEC_LAYERS decoder layers (4), each: masked cross-attention to the nodes (a query
  attends only to the nodes its current mask keeps, sigmoid >= MASK_THR; an empty mask attends to all), self-attention among the
  queries, feed-forward.
  Heads on a query: class = MLP -> n_classes + 1 (the last = no particle); mask logit = <Dense(query), node> / sqrt(dim);
  incidence = softmax over the queries of <MLP(query), MLP(node)> / sqrt(dim).
  Regression: proxies are computed first as incidence-weighted sums over the nodes and then refined by a net that sees
  [query, incidence-pooled node embedding, proxies, class probabilities]:
      energy     log10 E = log10(1 + sum_i I_ai q_i) + offset(net)
      direction  u = normalise(u_linefit + net),  u_linefit = cov(t, x) / var(t) of the nodes weighted by I_ai q_i
Loss (GLOW weights): Hungarian matching of queries to truth particles per decoder layer, cost = 2 x (-p[class]) + 1 x dice
  [+ 1 x incidence + 10 x regression at the last layer; first layer: dice only]; then
      2 x class CE (weight of "no particle" 0.5)  +  5 x mask BCE + 1 x mask dice  on every layer (class not on the first),
      1 x incidence cross-entropy  -sum_p I_true log I_pred  per node  +  10 x (|dlog10 E| + 1 - cos angle) / 2  on the last.
  Mask target: true incidence > MASK_MIN.
Training: AdamW, 5 % linear warm-up then cosine, gradient clipping, early stopping on the validation loss with the best weights
restored.  The split is made inside every node file by event number: event % K == 0 test, == 1 validation, the rest training
(--holdout K).  eval scores the test events of that split, or every event with --holdout 0 (a sample the model has not seen).
Truth enters only the loss and the scoring.

Outputs  <first node dir>/run_<tag>/   (eval: the run directory)
  log.txt, model_best.pt, model.pt (weights + configuration), and from the test events
  test_objects.csv   one row per truth particle (matched to the predicted object that shares most charge with it) and per
                     unmatched predicted object: class, probabilities, predicted energy and direction, charge purity / efficiency
                     against the truth (soft = from the incidence, hard = every node whole to its largest object), energy and
                     angular error
  test_events.csv    one row per event: true and predicted particle content
  test_report.txt    particle content of the events, object efficiency and fakes, class confusion, energy and angular resolution
  test_nodes.npz     predicted incidence and class probabilities per node (the input of seg_vs_truth.py)
"""
import argparse, glob, json, math, os, re, time
import numpy as np, pandas as pd, torch
from torch import nn
import torch.nn.functional as Fn

# ---------------------------------------------------------------- architecture (GLOW: 256, 6, 4, 16 heads, 150 queries)
DIM, ENC_LAYERS, DEC_LAYERS, HEADS, N_QUERIES = 256, 6, 4, 8, 8
N_FREQ = 8                                         # Fourier features per coordinate: wavelengths 1000 m ... 8 m
N_PROXY = 11
# ---------------------------------------------------------------- loss (hepattn clic/configs/base.yaml)
W_CLS, W_BCE, W_DICE, W_INC, W_REG = 2.0, 5.0, 1.0, 1.0, 10.0
NULL_WEIGHT = 0.5                                  # weight of the "no particle" class in the cross-entropy
MASK_MIN, MASK_THR = 0.01, 0.1                     # mask target: true incidence above; attention mask: sigmoid above
# ---------------------------------------------------------------- training
LR, LR_END, WARMUP, WEIGHT_DECAY, CLIP, BATCH, EPOCHS, PATIENCE = 2e-4, 2e-6, 0.05, 0.05, 1.0, 256, 100, 10
NODE_KEYS = ("feat", "pos", "t", "q", "inc")
EVENT_KEYS = ("p_class", "p_logE", "p_dir", "p_q", "p_npulse", "event", "E_vis_gev", "n_hits", "qtot")
OBJECT_COLUMNS = ("pred", "p_null", "q_pred", "purity_soft", "eff_soft", "purity_hard", "eff_hard", "logE_pred", "E_pred_gev", "dir_x", "dir_y",
                  "dir_z", "dlogE", "angle_deg", "angle_other_deg", "true_opening_deg")


# ======================================================================== data
class Events:
    """The events of one split: node arrays stored flat with offsets, targets and bookkeeping per event."""

    def __init__(self, chunks):
        cat = lambda k: np.concatenate([c[k] for c in chunks])
        for k in NODE_KEYS + EVENT_KEYS + ("sample", "part"):
            setattr(self, k, cat(k))
        self.off = np.concatenate([[0], np.cumsum(np.concatenate([c["n_nodes"] for c in chunks]))]).astype(np.int64)
        self.n = len(self.off) - 1

    def batch(self, idx, dev):
        """padded tensors of the events idx"""
        st, ln = self.off[idx], self.off[idx + 1] - self.off[idx]
        tot = int(ln.sum()); first = np.cumsum(ln) - ln
        src = np.repeat(st - first, ln) + np.arange(tot)
        B, L = len(idx), int(ln.max())
        row = np.repeat(np.arange(B), ln); col = np.arange(tot) - np.repeat(first, ln)

        def pad(a):
            out = np.zeros((B, L) + a.shape[1:], np.float32); out[row, col] = a[src]
            return torch.as_tensor(out, device=dev)

        valid = np.zeros((B, L), bool); valid[row, col] = True
        pc = self.p_class[idx]
        t = lambda a, dt=torch.float32: torch.as_tensor(np.ascontiguousarray(a), dtype=dt, device=dev)
        return dict(feat=pad(self.feat), pos=pad(self.pos), t=pad(self.t), q=pad(self.q), inc=pad(self.inc).transpose(1, 2),
                    pad=torch.as_tensor(~valid, device=dev), p_valid=t(pc >= 0, torch.bool), p_class=t(np.maximum(pc, 0), torch.long),
                    p_logE=t(np.nan_to_num(self.p_logE[idx])), p_dir=t(np.nan_to_num(self.p_dir[idx])))


def load_split(dirs, holdout, test_only=False):
    """node files of the directories -> Events for train / val / test by event number (event % holdout: 0 test, 1 validation, the
    rest training); holdout 0: every event is a test event"""
    files = sorted(sum([glob.glob(os.path.join(d, "nodes_*.npz")) for d in dirs], []))
    if not files:
        raise SystemExit(f"no nodes_*.npz in {dirs}")
    sets = {"train": [], "val": [], "test": []}; meta = {}
    for f in files:
        m = re.search(r"_part_(\d{4})", os.path.basename(f)); part = m.group(1) if m else "0000"
        z = np.load(f, allow_pickle=False); off = z["offsets"]; N = len(off) - 1; cnt = np.diff(off)
        if not meta:
            meta = dict(R=int(z["R"]), feature_names=[str(s) for s in z["feature_names"]], classes=[str(s) for s in z["classes"]])
        assert meta["feature_names"] == [str(s) for s in z["feature_names"]] and meta["classes"] == [str(s) for s in z["classes"]], \
            f"{f}: other features or classes than the first file (nodes made with another --labels?)"
        ev = np.arange(N)
        where = {"test": ev % holdout == 0, "val": ev % holdout == 1, "train": ev % holdout > 1} if holdout else {"test": np.ones(N, bool)}
        for name, sel in where.items():
            if not sel.any() or (test_only and name != "test"):
                continue
            nsel = np.repeat(sel, cnt)
            c = {k: z[k][nsel] for k in NODE_KEYS}; c.update({k: z[k][sel] for k in EVENT_KEYS})
            c.update(n_nodes=cnt[sel], sample=np.full(int(sel.sum()), str(z["sample"])), part=np.full(int(sel.sum()), part))
            sets[name].append(c)
    return {k: Events(v) if v else None for k, v in sets.items()}, meta


def subset(ev, idx):
    """the events idx of an Events object, as a new one"""
    nsel = np.zeros(len(ev.feat), bool)
    for s, f in zip(ev.off[idx], ev.off[idx + 1]):
        nsel[s:f] = True
    order = np.sort(idx)
    c = {k: getattr(ev, k)[nsel] for k in NODE_KEYS}; c.update({k: getattr(ev, k)[order] for k in EVENT_KEYS + ("sample", "part")})
    c["n_nodes"] = np.diff(ev.off)[order]
    return Events([c])


# ======================================================================== model
def mlp(sizes, drop=0.0):
    layers = []
    for i, (m, n) in enumerate(zip(sizes[:-1], sizes[1:])):
        layers.append(nn.Linear(m, n))
        if i < len(sizes) - 2:
            layers += [nn.SiLU()] + ([nn.Dropout(drop)] if drop else [])
    return nn.Sequential(*layers)


def fourier(pos):
    """sin / cos of the position at N_FREQ octaves; pos in units of 500 m"""
    a = pos[..., None] * (2.0 ** torch.arange(N_FREQ, device=pos.device, dtype=pos.dtype) * math.pi)
    return torch.cat([a.sin(), a.cos()], -1).flatten(-2)


class Attention(nn.Module):
    """multi-head attention of x [B,Lx,D] to y [B,Ly,D]; allowed [B, 1 or Lx, Ly] bool, True = may attend.
    Every row must allow at least one entry (the callers see to it)."""

    def __init__(self, d, h, drop):
        super().__init__()
        self.h, self.p = h, drop
        self.q, self.k, self.v, self.o = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)

    def forward(self, x, y, allowed=None):
        B, L, D = x.shape
        split = lambda t: t.view(B, -1, self.h, D // self.h).transpose(1, 2)
        a = Fn.scaled_dot_product_attention(split(self.q(x)), split(self.k(y)), split(self.v(y)),
                                            attn_mask=None if allowed is None else allowed[:, None],
                                            dropout_p=self.p if self.training else 0.0)
        return self.o(a.transpose(1, 2).reshape(B, L, D))


class EncLayer(nn.Module):
    def __init__(self, d, h, drop):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.att = Attention(d, h, drop)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(4 * d, d)); self.drop = nn.Dropout(drop)

    def forward(self, x, valid):
        h = self.n1(x)
        x = x + self.drop(self.att(h, h, valid[:, None, :]))
        return x + self.drop(self.ff(self.n2(x)))


class DecLayer(nn.Module):
    """Mask2Former order: masked cross-attention to the nodes, self-attention among the queries, feed-forward"""

    def __init__(self, d, h, drop):
        super().__init__()
        self.nc, self.ns, self.nf = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.ca, self.sa = Attention(d, h, drop), Attention(d, h, drop)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(4 * d, d)); self.drop = nn.Dropout(drop)

    def forward(self, q, x, allowed):
        q = q + self.drop(self.ca(self.nc(q), x, allowed))
        h = self.ns(q)
        q = q + self.drop(self.sa(h, h))
        return q + self.drop(self.ff(self.nf(q)))


class PFMaskFormer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d, h, drop = cfg["dim"], cfg["heads"], cfg["dropout"]
        self.cfg = cfg
        self.input_net = nn.Sequential(nn.Linear(cfg["n_feat"] + 6 * N_FREQ, d), nn.SiLU(), nn.Linear(d, d))
        self.encoder = nn.ModuleList([EncLayer(d, h, drop) for _ in range(cfg["enc_layers"])]); self.enc_norm = nn.LayerNorm(d)
        self.queries = nn.Parameter(torch.randn(cfg["queries"], d))
        self.decoder = nn.ModuleList([DecLayer(d, h, drop) for _ in range(cfg["dec_layers"])]); self.dec_norm = nn.LayerNorm(d)
        n_cls = len(cfg["classes"])
        self.class_net = mlp([d, d, d // 2, n_cls + 1])                          # the last output is "no particle"
        self.mask_net = nn.Linear(d, d)
        self.inc_query, self.inc_node = mlp([d, d, d]), mlp([d, d, d])
        self.reg_net = mlp([2 * d + N_PROXY + n_cls + 1, 2 * d, d, d // 2, 4], drop)
        for name, size in (("mu", cfg["n_feat"]), ("sd", cfg["n_feat"]), ("e_mu", 1), ("e_sd", 1)):
            self.register_buffer(name, torch.ones(size) if name in ("sd", "e_sd") else torch.zeros(size))
        w = torch.ones(n_cls + 1); w[-1] = NULL_WEIGHT
        self.register_buffer("cls_w", w)                                         # class weights of the cross-entropy

    def proxies(self, inc, x, b):
        """incidence-weighted sums over the nodes of every query: charge, line fit of position on time, size"""
        valid = (~b["pad"]).float()
        w = inc * (b["q"] * valid)[:, None, :]                                   # charge of node l given to query q [B,Q,L]
        Q = w.sum(-1); den = Q.clamp(min=1e-6)
        cen = torch.einsum("bql,blk->bqk", w, b["pos"]) / den[..., None]
        tm = (w * b["t"][:, None, :]).sum(-1) / den
        dt = b["t"][:, None, :] - tm[..., None]; dr = b["pos"][:, None, :, :] - cen[:, :, None, :]
        var_t = (w * dt * dt).sum(-1) / den
        v = torch.einsum("bql,bqlk->bqk", w * dt, dr) / den[..., None] / (var_t[..., None] + 1.0)   # m / ns; 1 ns^2 guards one node
        speed = v.norm(dim=-1); u = v / (speed[..., None] + 1e-6)
        rms = torch.sqrt((w * (dr * dr).sum(-1)).sum(-1) / den)
        iv = inc * valid[:, None, :]; n_eff = iv.sum(-1)
        logq = torch.log10(1 + Q)
        prox = torch.cat([logq[..., None], (speed.clamp(max=1.0) / 0.3)[..., None], u, cen / 500.0, (rms / 100.0)[..., None],
                          torch.log1p(n_eff)[..., None], (var_t.sqrt() / 500.0)[..., None]], -1)
        pooled = torch.einsum("bql,bld->bqd", iv, x) / (n_eff[..., None] + 1e-6)
        return prox, pooled, logq, u

    def heads(self, q, x, b, final):
        qn = self.dec_norm(q); s = 1.0 / math.sqrt(x.shape[-1])
        mask = (torch.einsum("bqd,bld->bql", self.mask_net(qn), x) * s).masked_fill(b["pad"][:, None, :], -30.0)
        out = {"mask": mask, "cls": self.class_net(qn)}
        if final:
            inc = (torch.einsum("bqd,bld->bql", self.inc_query(qn), self.inc_node(x)) * s).softmax(1)   # over the queries, per node
            prox, pooled, logq, u = self.proxies(inc.detach(), x, b)
            r = self.reg_net(torch.cat([qn, pooled, prox, out["cls"].detach().softmax(-1)], -1))
            d = u + r[..., 1:4]
            out.update(inc=inc, logE=logq + self.e_mu + self.e_sd * r[..., 0], dir=d / (d.norm(dim=-1, keepdim=True) + 1e-6))
        return out

    def forward(self, b, amp=False):
        """list of head outputs: before every decoder layer (mask, class) and after the last one (everything)"""
        dev_type = "cuda" if b["feat"].is_cuda else "cpu"
        with torch.autocast(dev_type, dtype=torch.bfloat16, enabled=amp):
            x = self.input_net(torch.cat([(b["feat"] - self.mu) / self.sd, fourier(b["pos"] / 500.0)], -1))
            for layer in self.encoder:
                x = layer(x, ~b["pad"])
            x = self.enc_norm(x)
        x32 = x.float()
        q = self.queries[None].expand(len(x), -1, -1)
        outs = []
        for layer in self.decoder:
            o = self.heads(q.float(), x32, b, False); outs.append(o)
            allowed = o["mask"].detach().sigmoid() >= MASK_THR
            allowed = (allowed | ~allowed.any(-1, keepdim=True)) & ~b["pad"][:, None, :]      # an empty mask attends to every node
            with torch.autocast(dev_type, dtype=torch.bfloat16, enabled=amp):
                q = layer(q, x, allowed)
        outs.append(self.heads(q.float(), x32, b, True))
        return outs


# ======================================================================== matching and loss
def assign(cost, valid):
    """Hungarian matching per event: cost [B,Q,P] (query, truth particle), valid [B,P] -> query of every particle [B,P].
    Exact and vectorised over the P <= 3 truth slots of the node files.  The entry of a missing particle is arbitrary."""
    B, Q, P = cost.shape
    c = torch.where(valid[:, None, :], cost.detach().float(), torch.zeros((), device=cost.device))
    if P == 1:
        return c[:, :, 0].argmin(1, keepdim=True)
    if P == 2:
        pair = c[:, :, 0, None] + c[:, None, :, 1] + 1e9 * torch.eye(Q, device=cost.device)[None]   # two particles, two queries
        k = pair.flatten(1).argmin(1)
        return torch.stack([k // Q, k % Q], 1)
    assert P == 3, "more than 3 truth slots"
    eye = torch.eye(Q, device=cost.device)
    pen = 1e9 * (eye[:, :, None] + eye[:, None, :] + eye[None, :, :])                    # any two queries equal
    trip = c[:, :, None, None, 0] + c[:, None, :, None, 1] + c[:, None, None, :, 2] + pen[None]
    k = trip.flatten(1).argmin(1)
    return torch.stack([k // (Q * Q), (k // Q) % Q, k % Q], 1)


def node_weights(b):
    """weight of every node in the incidence loss: 1 / nodes of the event"""
    w = (~b["pad"]).float()
    return (w / w.sum(-1, keepdim=True))[:, None, :]


def mask_target(b):
    """mask target [B,P,L]: true incidence > MASK_MIN"""
    return (b["inc"] > MASK_MIN).float()


def pair_costs(o, b, level):
    """matching cost of every (query, truth particle) pair; level 0 first layer, 1 intermediate, 2 final"""
    v = (~b["pad"])[:, None, :].float()
    prob = o["mask"].sigmoid() * v; m = mask_target(b)
    dice = 1 - (2 * torch.einsum("bql,bpl->bqp", prob, m) + 1) / (prob.sum(-1)[:, :, None] + m.sum(-1)[:, None, :] + 1)
    cost = W_DICE * dice
    if level >= 1:
        B, Q, _ = o["cls"].shape
        cost = cost - W_CLS * o["cls"].softmax(-1).gather(2, b["p_class"][:, None, :].expand(B, Q, -1))
    if level == 2:
        inc = -torch.einsum("bpl,bql->bqp", b["inc"], torch.log(o["inc"] + 1e-8) * node_weights(b))
        dE = (o["logE"][:, :, None] - b["p_logE"][:, None, :]).abs()
        cos = torch.einsum("bqk,bpk->bqp", o["dir"], b["p_dir"])
        cost = cost + W_INC * inc + W_REG * 0.5 * (dE + 1 - cos)
    return cost


def layer_loss(o, b, idx, level, cls_w):
    """loss terms of one set of head outputs after matching (idx [B,P] = query of every truth particle)"""
    pv = b["p_valid"].float(); n_obj = pv.sum().clamp(min=1e-6)
    pick = lambda a: a.gather(1, idx[:, :, None].expand(-1, -1, a.shape[-1]))           # [B,Q,L] -> [B,P,L]
    v = (~b["pad"])[:, None, :].float(); nv = v.sum(-1)
    ml = pick(o["mask"]); m = mask_target(b)
    bce = (Fn.binary_cross_entropy_with_logits(ml, m, reduction="none") * v).sum(-1) / nv
    p = ml.sigmoid() * v
    dice = 1 - (2 * (p * m).sum(-1) + 1) / (p.sum(-1) + m.sum(-1) + 1)
    L = {"bce": (bce * pv).sum() / n_obj, "dice": (dice * pv).sum() / n_obj}
    if level >= 1:
        B, Q, C = o["cls"].shape
        tgt = torch.full((B, Q), C - 1, dtype=torch.long, device=idx.device)      # unmatched queries: no particle
        for k in range(idx.shape[1]):
            rows = b["p_valid"][:, k].nonzero()[:, 0]; tgt[rows, idx[rows, k]] = b["p_class"][rows, k]
        ce = Fn.cross_entropy(o["cls"].flatten(0, 1), tgt.flatten(), weight=cls_w, reduction="none")
        L["cls"] = ce.sum() / cls_w[tgt.flatten()].sum()
    if level == 2:
        ce = -(b["inc"] * torch.log(pick(o["inc"]) + 1e-8) * node_weights(b)).sum(-1)    # [B,P]
        L["inc"] = (ce * pv).sum(-1).mean()
        e = o["logE"].gather(1, idx); u = o["dir"].gather(1, idx[:, :, None].expand(-1, -1, 3))
        L["reg_E"] = ((e - b["p_logE"]).abs() * pv).sum() / n_obj
        L["reg_dir"] = ((1 - (u * b["p_dir"]).sum(-1)) * pv).sum() / n_obj
    return L


def criterion(outs, b, cls_w):
    """total loss, its terms (mask and class summed over the layers) and the final matching; cls_w = model.cls_w"""
    tot, terms = 0.0, {}
    for k, o in enumerate(outs):
        level = 2 if k == len(outs) - 1 else min(k, 1)
        idx = assign(pair_costs(o, b, level), b["p_valid"])
        L = layer_loss(o, b, idx, level, cls_w)
        tot = tot + W_BCE * L["bce"] + W_DICE * L["dice"] + (W_CLS * L["cls"] if "cls" in L else 0.0)
        if level == 2:
            tot = tot + W_INC * L["inc"] + W_REG * 0.5 * (L["reg_E"] + L["reg_dir"])
        for name, val in L.items():
            terms[name] = terms.get(name, 0.0) + float(val.detach())
    return tot, terms, idx


def content_right(o, b):
    """per event: the predicted classes (queries whose class is not null) are exactly the true ones"""
    kind = o["cls"].argmax(-1)
    ok = torch.ones(len(kind), dtype=torch.bool, device=kind.device)
    for c in range(o["cls"].shape[-1] - 1):
        ok &= (kind == c).sum(1) == ((b["p_class"] == c) & b["p_valid"]).sum(1)
    return ok


# ======================================================================== prediction and scoring
@torch.no_grad()
def predict(model, ev, dev, amp, bs=1024):
    """final head outputs of every event: class probabilities [N,Q,C+1], logE [N,Q], dir [N,Q,3], incidence per node [M,Q]"""
    model.eval(); cls, logE, dr, inc = [], [], [], []
    for i in range(0, ev.n, bs):
        idx = np.arange(i, min(i + bs, ev.n)); b = ev.batch(idx, dev)
        o = model(b, amp)[-1]
        cls.append(o["cls"].softmax(-1).cpu().numpy()); logE.append(o["logE"].cpu().numpy()); dr.append(o["dir"].cpu().numpy())
        inc.append(o["inc"].transpose(1, 2)[~b["pad"]].cpu().numpy())                     # [nodes of the batch, Q], event by event
    model.train()
    return dict(cls=np.concatenate(cls), logE=np.concatenate(logE), dir=np.concatenate(dr), inc=np.concatenate(inc))


def angle(u, v):
    return float(np.degrees(np.arccos(np.clip(np.dot(u, v), -1.0, 1.0))))


def score(ev, pr, classes):
    """objects and events tables of a split.  Predicted objects = queries whose most probable class is not null; they
    share the charge of every node between them (incidence renormalised over the objects).  A truth particle is matched
    to the object that shares most charge with it (Hungarian on the shared charge)."""
    from scipy.optimize import linear_sum_assignment
    n_cls = len(classes)
    name = lambda k: classes[k] if 0 <= k < n_cls else "none"
    content = lambda n: "+".join(sum([[classes[c]] * n[c] for c in range(n_cls)], [])) or "none"
    kin = lambda e, k: dict(pred=name(int(pr["cls"][e, k].argmax())), **{f"p_{c}": float(pr["cls"][e, k, j]) for j, c in enumerate(classes)},
                            p_null=float(pr["cls"][e, k, n_cls]), logE_pred=float(pr["logE"][e, k]), E_pred_gev=float(10 ** pr["logE"][e, k]),
                            dir_x=float(pr["dir"][e, k, 0]), dir_y=float(pr["dir"][e, k, 1]), dir_z=float(pr["dir"][e, k, 2]))
    objs, events = [], []
    for e in range(ev.n):
        sl = slice(ev.off[e], ev.off[e + 1]); q = ev.q[sl].astype(np.float64); T = ev.inc[sl].astype(np.float64)
        kind = pr["cls"][e].argmax(1); live = np.flatnonzero(kind != n_cls)
        I = pr["inc"][sl][:, live].astype(np.float64)
        on_null = float(q @ (1 - I.sum(1)) / q.sum()) if len(live) else 1.0               # charge the queries called null hold
        I = I / np.maximum(I.sum(1, keepdims=True), 1e-9)
        owner = I.argmax(1) if len(live) else np.full(len(q), -1)
        truth = [int(p) for p in np.flatnonzero(ev.p_class[e] >= 0)]
        shared = np.array([[np.sum(np.minimum(I[:, a], T[:, p]) * q) for p in truth] for a in range(len(live))]).reshape(len(live), len(truth))
        ra, rp = linear_sum_assignment(-shared) if shared.size else ((), ())
        match = {truth[p]: int(a) for a, p in zip(ra, rp) if shared[a, p] > 0}
        base = dict(sample=ev.sample[e], part=ev.part[e], event=int(ev.event[e]), n_hits=int(ev.n_hits[e]), n_nodes=len(q))
        for j, p in enumerate(truth):
            cls_t = int(ev.p_class[e, p]); qp = float(T[:, p] @ q)
            r = dict(base, slot=p, true=name(cls_t), n_pulses=int(ev.p_npulse[e, p]), q_true=float(ev.p_q[e, p]),
                     logE_true=float(ev.p_logE[e, p]), matched=int(p in match))
            if p in match:
                a = match[p]; k = live[a]; own = owner == a; qa = float(I[:, a] @ q)
                r.update(q_pred=qa, purity_soft=shared[a, j] / max(qa, 1e-9), eff_soft=shared[a, j] / max(qp, 1e-9),
                         purity_hard=float((T[own, p] @ q[own]) / q[own].sum()) if own.any() else np.nan,
                         eff_hard=float((T[own, p] @ q[own]) / max(qp, 1e-9)), angle_deg=angle(pr["dir"][e, k], ev.p_dir[e, p]), **kin(e, k))
                r["dlogE"] = r["logE_pred"] - r["logE_true"]
                other = [o for o in truth if o != p]
                if other:                                                                 # control: is it the other particle's direction?
                    r["angle_other_deg"] = angle(pr["dir"][e, k], ev.p_dir[e, other[0]])
                    r["true_opening_deg"] = angle(ev.p_dir[e, p], ev.p_dir[e, other[0]])
            objs.append(r)
        for a in set(range(len(live))) - set(match.values()):                             # predicted objects without a truth particle
            objs.append(dict(base, slot=-1, true="none", matched=0, q_pred=float(I[:, a] @ q), **kin(e, live[a])))
        nt = [int(np.sum(ev.p_class[e][truth] == c)) for c in range(n_cls)]; npred = [int(np.sum(kind == c)) for c in range(n_cls)]
        events.append(dict(base, true_content=content(nt), pred_content=content(npred), n_true=len(truth), n_pfo=len(live),
                           content_right=int(nt == npred), charge_on_null=on_null, qtot=float(ev.qtot[e]), E_vis_gev=float(ev.E_vis_gev[e])))
    O = pd.DataFrame(objs)
    for col in OBJECT_COLUMNS + tuple(f"p_{c}" for c in classes):  # present even when nothing was predicted or matched
        if col not in O:
            O[col] = np.nan
    lead = ["sample", "part", "event", "slot", "true", "pred", "matched"] + [f"p_{c}" for c in classes] + ["p_null"]
    return O[lead + [c for c in O.columns if c not in lead]], pd.DataFrame(events)


def report(O, E, classes):
    """text of test_report.txt"""
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    pct = lambda x: f"{100 * x:.1f} %"
    out = [f"{len(E)} test events: " + ", ".join(f"{s} {n}" for s, n in E["sample"].value_counts().items()), f"classes: {', '.join(classes)}"]
    # ---- particle content of the event
    X = E.assign(pred_content=E.pred_content.where(E.pred_content.map(E.pred_content.value_counts(normalize=True)) >= 0.005, "other"))
    tab = pd.crosstab(X.true_content, X.pred_content, normalize="index")
    recall = [np.mean(g.pred_content == k) for k, g in E.groupby("true_content")]
    out += ["", "PARTICLE CONTENT of the event: predicted particles (queries whose class is not null) against the true ones",
            "rows = truth, row %; predicted contents below 0.5 % of the events are summed in 'other'", (100 * tab).round(1).to_string(),
            f"content exactly right (classes and multiplicity): {pct(E.content_right.mean())} of the events; balanced over the true contents "
            f"(mean of the diagonal, {len(recall)} rows): {pct(np.mean(recall))}"]
    # ---- objects
    T = O[O.slot >= 0]; fake = O[O.slot < 0]
    out += ["", "OBJECTS  (found = matched to a predicted object of the right class; identified = found with charge purity > 0.5 and",
            "efficiency > 0.5, every node given whole to its largest object)"]
    rows = []
    for (s, cls), g in T.groupby(["sample", "true"]):
        ok = (g.matched == 1) & (g.pred == cls)
        rows.append({"sample": s, "particle": cls, "n": len(g), "matched %": 100 * g.matched.mean(), "found %": 100 * ok.mean(),
                     "identified %": 100 * (ok & (g.purity_hard > 0.5) & (g.eff_hard > 0.5)).mean(),
                     "purity hard": g.purity_hard[ok].median(), "eff hard": g.eff_hard[ok].median(),
                     "purity soft": g.purity_soft[ok].median(), "eff soft": g.eff_soft[ok].median()})
    out += [pd.DataFrame(rows).round(2).to_string(index=False),
            f"predicted objects without a truth particle: {len(fake)} = {len(fake) / len(E):.3f} per event; "
            f"charge left on null queries: mean {pct(E.charge_on_null.mean())}"]
    # ---- classes of the matched objects
    M = T[T.matched == 1]
    if len(M):
        out += ["", "CLASS of the matched objects, rows = true class of the particle, row %",
                (100 * pd.crosstab(M.true, M.pred, normalize="index")).round(1).to_string()]
    # ---- energy and direction of the found objects
    F = T[(T.matched == 1) & (T.pred == T.true)]
    out += ["", "ENERGY AND DIRECTION of the found objects (dlogE = log10 E_pred / E_true; width = half the 16-84 % interval; truth width = the",
            "same for log10 E_true itself: a dlogE width that is not below it means the energy is not measured, only its mean is known)"]
    rows = []
    for (s, cls), g in F.groupby(["sample", "true"]):
        lo, mid, hi = np.percentile(g.dlogE, [16, 50, 84]); a50, a68 = np.percentile(g.angle_deg, [50, 68])
        tl, th = np.percentile(g.logE_true, [16, 84])
        r = {"sample": s, "particle": cls, "n": len(g), "dlogE median": mid, "dlogE width": 0.5 * (hi - lo), "truth width": 0.5 * (th - tl),
             "angle median deg": a50, "angle 68 % deg": a68}
        if g.angle_other_deg.notna().any():
            r.update({"to the other particle deg": g.angle_other_deg.median(), "true opening deg": g.true_opening_deg.median()})
        rows.append(r)
    out += [pd.DataFrame(rows).round(2).to_string(index=False) if rows else "no object found"]
    if F.true_opening_deg.notna().any():
        out += ["   'to the other particle' = angle between the prediction and the true direction of the OTHER particle of the event; 'true opening' = angle",
                "   between the two true directions.  A direction that is no closer to its own truth than to the other particle carries no information",
                "   of its own."]
    return "\n".join(out) + "\n"


def evaluate(model, te, od, say, dev, amp):
    classes = model.cfg["classes"]
    pr = predict(model, te, dev, amp)
    O, E = score(te, pr, classes)
    O.to_csv(os.path.join(od, "test_objects.csv"), index=False, float_format="%.4f")
    E.to_csv(os.path.join(od, "test_events.csv"), index=False, float_format="%.4f")
    txt = report(O, E, classes); open(os.path.join(od, "test_report.txt"), "w").write(txt); say(txt)
    np.savez_compressed(os.path.join(od, "test_nodes.npz"), inc=pr["inc"].astype(np.float32), cls=pr["cls"].astype(np.float32),
                        logE=pr["logE"], dir=pr["dir"], offsets=te.off, sample=te.sample, part=te.part, event=te.event, classes=np.array(classes))


# ======================================================================== training
def set_statistics(model, tr):
    """feature standardisation and the scale of the energy offset from the training events; returns the truth particles per class"""
    model.mu.copy_(torch.as_tensor(tr.feat.mean(0))); sd = tr.feat.std(0)
    model.sd.copy_(torch.as_tensor(np.where(sd < 1e-3, 1.0, sd)))
    node_ev = np.repeat(np.arange(tr.n), np.diff(tr.off)); res = []
    for p in range(tr.inc.shape[1]):                                                     # log10 E - log10(1 + true charge on the nodes)
        ok = tr.p_class[:, p] >= 0
        qp = np.bincount(node_ev, tr.q * tr.inc[:, p], tr.n)
        res.append(tr.p_logE[ok, p] - np.log10(1 + qp[ok]))
    res = np.concatenate(res)
    model.e_mu.fill_(float(res.mean())); model.e_sd.fill_(float(max(res.std(), 1e-3)))
    return np.bincount(tr.p_class[tr.p_class >= 0], minlength=len(model.cls_w) - 1)


def train(a):
    if a.holdout < 3:
        raise SystemExit("train needs --holdout K with K >= 3 (event % K: 0 test, 1 validation, the rest training)")
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"; amp = dev == "cuda"
    od = os.path.join(a.nodes[0], f"{'smoke' if a.smoke else 'run'}_{a.tag}"); os.makedirs(od, exist_ok=True)
    log = open(os.path.join(od, "log.txt"), "a")
    say = lambda s: (print(s, flush=True), log.write(s + "\n"), log.flush())
    S, meta = load_split(a.nodes, a.holdout)
    tr, va, te = S["train"], S["val"], S["test"]
    if tr is None or va is None or te is None:
        raise SystemExit("an empty split: too few events for --holdout")
    if a.smoke:                                                    # code check: a few events, two epochs
        tr, va, te = (subset(x, rng.permutation(x.n)[:k]) for x, k in ((tr, 256), (va, 128), (te, 128)))
        a.epochs, a.batch = 2, 32
    cfg = dict(n_feat=tr.feat.shape[1], dim=a.dim, enc_layers=a.enc_layers, dec_layers=a.dec_layers, heads=a.heads, queries=a.queries,
               dropout=a.dropout, R=meta["R"], feature_names=meta["feature_names"], classes=meta["classes"], split=dict(holdout=a.holdout),
               weights=dict(cls=W_CLS, bce=W_BCE, dice=W_DICE, inc=W_INC, reg=W_REG, null=NULL_WEIGHT))
    model = PFMaskFormer(cfg).to(dev); count = set_statistics(model, tr)
    if a.init:                                                     # fine-tuning: start from the weights of another run
        ck = torch.load(a.init, map_location=dev); sd_new = model.state_dict()
        same = {k: v for k, v in ck["model"].items() if k in sd_new and v.shape == sd_new[k].shape and k != "cls_w"}
        missing = [k for k in sd_new if k not in same and k != "cls_w"]; model.load_state_dict(same, strict=False)
        cfg["init"] = dict(path=a.init, classes=ck["cfg"]["classes"], R=ck["cfg"]["R"], not_loaded=missing)
        how = "by index" if len(cfg["classes"]) == len(ck["cfg"]["classes"]) else "another number of classes: the class head and the first regression layer start fresh"
        say(f"init from {a.init} (classes {ck['cfg']['classes']} -> {cfg['classes']} {how}; feature and energy statistics of the checkpoint kept; "
            f"not loaded: {missing or 'nothing'})")
    n_par = sum(p.numel() for p in model.parameters())
    say(f"nodes {a.nodes} (R = {meta['R']} m): {tr.n} train / {va.n} val / {te.n} test events, device {dev}, {n_par / 1e6:.1f} M parameters")
    say("train events per sample: " + ", ".join(f"{s} {int(np.sum(tr.sample == s))}" for s in np.unique(tr.sample))
        + f"; nodes per event mean {len(tr.feat) / tr.n:.1f}, max {int(np.diff(tr.off).max())}")
    say("truth particles per class (class weight): " + ", ".join(f"{c} {int(k)} ({float(w):.2f})" for c, k, w in zip(cfg["classes"], count, model.cls_w))
        + f"; no particle ({float(model.cls_w[-1]):.2f})")
    say(f"model {json.dumps({k: v for k, v in cfg.items() if k not in ('feature_names', 'split')})}; lr {a.lr:g} -> {LR_END:g} (warm-up {WARMUP:g}), "
        f"weight decay {a.weight_decay:g}, batch {a.batch}, epochs <= {a.epochs}, patience {a.patience}, "
        f"energy offset {float(model.e_mu):.3f} +- {float(model.e_sd):.3f} dex")
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    spe = math.ceil(tr.n / a.batch); total = a.epochs * spe; warm = max(1, int(WARMUP * total))
    shape = lambda s: (s + 1) / warm if s < warm else LR_END / a.lr + (1 - LR_END / a.lr) * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm)))
    sch = torch.optim.lr_scheduler.LambdaLR(opt, shape)

    @torch.no_grad()
    def validate():
        model.eval(); tot, terms, right, nb = 0.0, {}, 0, 0
        for i in range(0, va.n, 1024):
            b = va.batch(np.arange(i, min(i + 1024, va.n)), dev); outs = model(b, amp)
            loss, t, _ = criterion(outs, b, model.cls_w); w = len(b["feat"])
            tot += float(loss) * w; right += int(content_right(outs[-1], b).sum()); nb += w
            for k, v in t.items():
                terms[k] = terms.get(k, 0.0) + v * w
        model.train()
        return tot / nb, {k: v / nb for k, v in terms.items()}, right / nb

    best, best_ep, bad, t_start = float("inf"), 0, 0, time.time()
    for ep in range(a.epochs):
        t0 = time.time(); order = rng.permutation(tr.n); ls = []
        for i in range(0, tr.n, a.batch):
            b = tr.batch(np.sort(order[i:i + a.batch]), dev)
            loss, _, _ = criterion(model(b, amp), b, model.cls_w)
            if not torch.isfinite(loss):
                raise SystemExit(f"non-finite loss in epoch {ep + 1}")
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
            opt.step(); sch.step(); ls.append(loss.item())
        vloss, vt, vright = validate()
        say(f"epoch {ep + 1}/{a.epochs}  train loss {np.mean(ls):.4f}  val loss {vloss:.4f}  val content right {100 * vright:.2f} %  "
            + "  ".join(f"{k} {v:.3f}" for k, v in vt.items()) + f"  lr {opt.param_groups[0]['lr']:.1e}  ({time.time() - t0:.0f}s)")
        torch.save({"model": model.state_dict(), "cfg": cfg}, os.path.join(od, "model.pt"))
        if vloss < best - 1e-4:
            best, best_ep, bad = vloss, ep + 1, 0
            torch.save({"model": model.state_dict(), "cfg": cfg}, os.path.join(od, "model_best.pt"))
        else:
            bad += 1
            if bad >= a.patience:
                say(f"early stopping: no val-loss improvement for {a.patience} epochs (best {best:.4f} at epoch {best_ep})"); break
        if a.time_limit and (time.time() - t_start) / 3600 > a.time_limit:
            say(f"time limit {a.time_limit} h reached after epoch {ep + 1} (best {best:.4f} at epoch {best_ep})"); break
    model.load_state_dict(torch.load(os.path.join(od, "model_best.pt"), map_location=dev)["model"])
    say(f"restored best epoch {best_ep} (val loss {best:.4f}); total {(time.time() - t_start) / 60:.1f} min")
    evaluate(model, te, od, say, dev, amp)


def eval_run(a):
    if not a.run:
        raise SystemExit("eval needs --run")
    dev = "cuda" if torch.cuda.is_available() else "cpu"; amp = dev == "cuda"
    log = open(os.path.join(a.run, "log.txt"), "a")
    say = lambda s: (print(s, flush=True), log.write(s + "\n"), log.flush())
    ck = torch.load(os.path.join(a.run, a.ckpt), map_location=dev)
    model = PFMaskFormer(ck["cfg"]).to(dev); model.load_state_dict(ck["model"]); model.eval()
    holdout = ck["cfg"]["split"]["holdout"] if a.holdout is None else a.holdout    # the test events of the training, unless asked otherwise
    S, meta = load_split(a.nodes, holdout, test_only=True)
    assert meta["feature_names"] == ck["cfg"]["feature_names"], "the nodes have other features than the checkpoint"
    say(f"eval {a.ckpt} of {a.run} on {S['test'].n} test events of {a.nodes} (R = {meta['R']} m; trained at R = {ck['cfg']['R']} m), device {dev}")
    evaluate(model, S["test"], a.run, say, dev, amp)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["train", "eval"])
    ap.add_argument("--nodes", nargs="+", required=True, help="output directories of pf_nodes.py")
    ap.add_argument("--tag", default="v1", help="train: the run directory is <first node dir>/run_<tag>")
    ap.add_argument("--run", help="eval: run directory holding the checkpoint; the outputs go there")
    ap.add_argument("--ckpt", default="model_best.pt")
    ap.add_argument("--holdout", type=int, default=None, help="event %% K == 0 test, 1 validation, the rest training (train: default 5; "
                    "eval: default that of the training, 0 = every event)")
    ap.add_argument("--init", default=None, help="train: start from the weights of this checkpoint (fine-tuning); classes mapped by index")
    ap.add_argument("--dim", type=int, default=DIM); ap.add_argument("--enc-layers", type=int, default=ENC_LAYERS)
    ap.add_argument("--dec-layers", type=int, default=DEC_LAYERS); ap.add_argument("--heads", type=int, default=HEADS)
    ap.add_argument("--queries", type=int, default=N_QUERIES); ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=LR); ap.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
    ap.add_argument("--batch", type=int, default=BATCH); ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--patience", type=int, default=PATIENCE); ap.add_argument("--time-limit", type=float, default=0.0, help="hours")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true", help="code check: 256 events, 2 epochs -> <node dir>/smoke_<tag>")
    a = ap.parse_args()
    if a.mode == "train":
        a.holdout = 5 if a.holdout is None else a.holdout; train(a)
    else:
        eval_run(a)


if __name__ == "__main__":
    main()
