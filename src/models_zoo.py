"""model zoo: statistical, classical-ML and deep-learning forecasters on a common interface.

Every forecaster maps a window -> (N, 3) point forecasts for t+1/3/5, and quantile models additionally
-> (N, 3, Q) forecasts at QLEVELS. Deep models train on GPU when available.
"""
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

import tempwave as tw

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
QLEVELS = np.array([0.1, 0.25, 0.5, 0.75, 0.9])
NH = len(tw.HORIZONS)


# ------------------------------------------------------------------------------- statistical
def stat_forecasts(ctx):
    """ctx: (N, CTX) raw throughput history, NaN-padded on the left."""
    last = ctx[:, -1]
    h5 = np.clip(ctx[:, -5:], 1.0, None)
    hm = np.where(np.isnan(h5).any(1), last, 5 / np.nansum(1 / h5, 1))
    ew = np.copy(ctx[:, -20])
    ew = np.where(np.isnan(ew), last, ew)
    for k in range(-19, 0):
        v = ctx[:, k]
        ew = np.where(np.isnan(v), ew, 0.5 * v + 0.5 * ew)
    rep = lambda v: np.repeat(np.clip(v, 0, None)[:, None], NH, 1)
    return {"Persistence": rep(last), "HarmonicMean": rep(hm), "EWMA(0.5)": rep(ew)}


# ------------------------------------------------------------------------------- deep models
class MLP(nn.Module):
    def __init__(self, nf, L, nout):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(nf * L, 128), nn.ReLU(), nn.Dropout(0.1),
                                 nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, nout))

    def forward(self, x):
        return self.net(x)


class RNN(nn.Module):
    def __init__(self, nf, L, nout, cell="lstm", hid=48):
        super().__init__()
        self.rnn = (nn.LSTM if cell == "lstm" else nn.GRU)(nf, hid, 2, batch_first=True, dropout=0.1)
        self.head = nn.Linear(hid, nout)

    def forward(self, x):
        o, _ = self.rnn(x)
        return self.head(o[:, -1])


class TempWaveNet(nn.Module):
    """Phase-1/2 TempWave-5G backbone (Conv1D -> 2-layer GRU -> joint head)."""

    def __init__(self, nf, L, nout, hid=32):
        super().__init__()
        self.conv = nn.Conv1d(nf, 32, 3, padding=1)
        self.gru = nn.GRU(32, hid, 2, batch_first=True, dropout=0.1)
        self.head = nn.Linear(hid, nout)

    def forward(self, x):
        z = torch.relu(self.conv(x.transpose(1, 2))).transpose(1, 2)
        o, _ = self.gru(z)
        return self.head(o[:, -1])


class TCN(nn.Module):
    def __init__(self, nf, L, nout, ch=48, k=3):
        super().__init__()
        self.blocks = nn.ModuleList()
        c_in = nf
        for d in [1, 2, 4, 8]:
            self.blocks.append(nn.ModuleDict(dict(
                conv1=nn.Conv1d(c_in, ch, k, dilation=d), conv2=nn.Conv1d(ch, ch, k, dilation=d),
                res=nn.Conv1d(c_in, ch, 1) if c_in != ch else nn.Identity())))
            self.blocks[-1].d = d
            c_in = ch
        self.k = k
        self.head = nn.Linear(ch, nout)

    def forward(self, x):
        h = x.transpose(1, 2)
        for b in self.blocks:
            p = (self.k - 1) * b.d
            z = torch.relu(b.conv1(Fn.pad(h, (p, 0))))
            z = torch.relu(b.conv2(Fn.pad(z, (p, 0))))
            h = torch.relu(z + b.res(h))
        return self.head(h[:, :, -1])


class DLinear(nn.Module):
    """Zeng et al. AAAI'23: moving-average trend/remainder decomposition + linear maps over time."""

    def __init__(self, nf, L, nout, ma=5):
        super().__init__()
        self.ma = ma
        self.lt = nn.Linear(L, nout)
        self.ls = nn.Linear(L, nout)
        self.mix = nn.Linear(nf, 1)

    def forward(self, x):
        xt = x.transpose(1, 2)                                            # (B, F, L)
        p = (self.ma - 1) // 2
        trend = Fn.avg_pool1d(Fn.pad(xt, (p, self.ma - 1 - p), mode="replicate"), self.ma, 1)
        out = self.lt(trend) + self.ls(xt - trend)                        # (B, F, nout)
        return self.mix(out.transpose(1, 2)).squeeze(-1)


class PatchTST(nn.Module):
    """Nie et al. ICLR'23-style: patching + Transformer encoder (channel-mixing variant for small data)."""

    def __init__(self, nf, L, nout, patch=8, stride=4, d=48, layers=2, heads=4):
        super().__init__()
        self.patch, self.stride = patch, stride
        n = (L - patch) // stride + 1
        self.embed = nn.Linear(patch * nf, d)
        self.pos = nn.Parameter(torch.randn(1, n, d) * 0.02)
        enc = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout=0.1, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(enc, layers)
        self.head = nn.Linear(n * d, nout)

    def forward(self, x):
        p = x.unfold(1, self.patch, self.stride)                          # (B, n, F, patch)
        z = self.embed(p.flatten(2)) + self.pos
        return self.head(self.enc(z).flatten(1))


class SwiftWave(nn.Module):
    """SwiftWave-5G: edge-oriented, regime-aware multi-horizon throughput forecaster.

    * no recurrence: causal dilated depthwise-separable convolutions (parallel, few MACs)
    * log-residual: forecasts Δ = log1p(y) - log1p(current tput), so dynamics are scale-free (20 Mbps vs 2 Gbps)
    * multi-scale statistics of log-throughput (5/10/30 s) fed straight to the head (what made GBDTs strong)
    * regime-gated mixture of K tiny linear experts; the gate sees HO/radio context + volatility (inspectable)
    * two heads: monotone quantiles (pinball) and an asymmetric-loss point forecast (streaming-safe)
    Output (in SCALE units): [point(3) | quantiles(3*Q)].
    """

    def __init__(self, nf, L, nout, mu0=0.0, sd0=1.0, ch=24, K=4, log_residual=True, stats=True, dil=(1, 2, 4, 8)):
        super().__init__()
        self.register_buffer("mu0", torch.tensor(float(mu0)))
        self.register_buffer("sd0", torch.tensor(float(sd0)))
        self.log_residual, self.use_stats, self.K, self.nq = log_residual, stats, K, len(QLEVELS)
        self.inp = nn.Conv1d(nf + 1, ch, 1)
        self.dw = nn.ModuleList([nn.Conv1d(ch, ch, 3, dilation=d, groups=ch) for d in dil])
        self.pw = nn.ModuleList([nn.Conv1d(ch, ch, 1) for _ in dil])
        self.dil = dil
        ns = 11 if stats else 0
        hdim = 2 * ch + ns
        self.norm = nn.LayerNorm(hdim)
        nout_e = NH * (1 + self.nq)
        self.experts = nn.Linear(hdim, K * nout_e)                       # K experts as one fused matmul
        self.gate = nn.Sequential(nn.Linear(ns + nf, 16), nn.GELU(), nn.Linear(16, K)) if K > 1 else None
        self.last_gate = None

    def _stats(self, lt):                                                 # lt: (B, L) log1p throughput
        feats = []
        for w in (5, 10, 30):
            s = lt[:, -w:]
            feats += [s.mean(1), s.std(1)]
        t = torch.arange(10, dtype=lt.dtype, device=lt.device)
        tc = t - t.mean()
        slope = ((lt[:, -10:] - lt[:, -10:].mean(1, keepdim=True)) * tc).sum(1) / (tc * tc).sum()
        feats += [lt[:, -30:].min(1).values, lt[:, -30:].max(1).values, slope,
                  lt[:, -1] - lt[:, -2], lt[:, -1]]
        return torch.stack(feats, 1)

    def forward(self, x):
        raw = torch.clamp(x[..., 0] * self.sd0 + self.mu0, min=0.0)      # un-standardise throughput (Mbps)
        lt = torch.log(raw + 1.0)                                         # log1p (ONNX-exportable form)
        anchor = lt[:, -1:] if self.log_residual else torch.zeros_like(lt[:, -1:])
        z = torch.cat([x, (lt - anchor).unsqueeze(-1)], -1).transpose(1, 2)
        h = self.inp(z)
        for d, dw, pw in zip(self.dil, self.dw, self.pw):
            h = h + pw(Fn.gelu(dw(Fn.pad(h, (2 * d, 0)))))                # causal residual block
        st = self._stats(lt) if self.use_stats else h.new_zeros(len(x), 0)
        feat = self.norm(torch.cat([h[:, :, -1], h.mean(-1), st], 1))
        e = self.experts(feat).view(len(x), self.K, NH, 1 + self.nq)
        if self.gate is not None:
            g = torch.softmax(self.gate(torch.cat([st, x[:, -1]], 1)), -1)
            self.last_gate = g.detach()
            o = (g[:, :, None, None] * e).sum(1)
        else:
            o = e[:, 0]
        point = o[..., 0]
        med = o[..., 1]
        inc = Fn.softplus(o[..., 2:])                                     # monotone quantiles around the median
        k = self.nq // 2
        lo = med.unsqueeze(-1) - torch.flip(torch.cumsum(inc[..., :k], -1), [-1])
        hi = med.unsqueeze(-1) + torch.cumsum(inc[..., k:], -1)
        q = torch.cat([lo, med.unsqueeze(-1), hi], -1)
        base = anchor.squeeze(-1)[:, None]
        to_y = lambda v: (torch.exp(torch.clamp(v + (base if v.dim() == 2 else base[..., None]), max=9.0)) - 1.0) / 1000.0
        if not self.log_residual:
            to_y = lambda v: (torch.exp(torch.clamp(v, max=9.0)) - 1.0) / 1000.0
        return torch.cat([to_y(point), to_y(q).flatten(1)], 1)


ARCHS = {"MLP": MLP, "LSTM": lambda *a: RNN(*a, cell="lstm"), "GRU": lambda *a: RNN(*a, cell="gru"),
         "TCN": TCN, "DLinear": DLinear, "PatchTST": PatchTST, "TempWave": TempWaveNet, "SwiftWave": SwiftWave}


# ---------------------------------------------------------------------------------- training
def asym_loss(p, y, lam):
    e = p - y
    return (torch.where(e > 0, lam, 1.0) * e * e).mean()


def pinball(p, y, q):
    """p: (B, H, Q), y: (B, H), q: (Q,)"""
    e = y.unsqueeze(-1) - p
    return torch.maximum(q * e, (q - 1) * e).mean()


def train(arch, Xtr, Ytr, Xva, Yva, L, loss="mse", lam=3.0, seed=0, epochs=60, patience=6, lr=2e-3, bs=512,
          arch_kw=None):
    torch.manual_seed(seed)
    np.random.seed(seed)
    quant = loss == "quantile"
    swift = loss == "swift"                                    # SwiftWave: asym point head + pinball quantile head
    nout = NH * len(QLEVELS) if quant else NH
    net = ARCHS[arch](Xtr.shape[-1], L, nout, **(arch_kw or {})).to(DEV)
    q = torch.tensor(QLEVELS, dtype=torch.float32, device=DEV)

    def lossf(out, y):
        if swift:
            return asym_loss(out[:, :NH], y, lam) + pinball(out[:, NH:].view(-1, NH, len(QLEVELS)), y, q)
        if quant:
            return pinball(out.view(-1, NH, len(QLEVELS)), y, q)
        return asym_loss(out, y, lam if loss == "asym" else 1.0)

    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    Xtr_t = torch.from_numpy(Xtr[:, -L:]).to(DEV)
    Ytr_t = torch.from_numpy(Ytr / tw.SCALE).to(DEV)
    Xva_t = torch.from_numpy(Xva[:, -L:]).to(DEV)
    Yva_t = torch.from_numpy(Yva / tw.SCALE).to(DEV)
    best, state, bad = np.inf, None, 0
    g = torch.Generator(device="cpu").manual_seed(seed)
    t0 = time.time()
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(Xtr_t), generator=g).to(DEV)
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            opt.zero_grad()
            l = lossf(net(Xtr_t[b]), Ytr_t[b])
            l.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        net.eval()
        with torch.no_grad():
            v = np.mean([lossf(net(Xva_t[i:i + 4096]), Yva_t[i:i + 4096]).item()
                         for i in range(0, len(Xva_t), 4096)])
        if v < best - 1e-7:
            best, bad, state = v, 0, {k: t.detach().clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(state)
    net.eval()
    net.L, net.quant, net.swift, net.train_time = L, quant, swift, time.time() - t0
    return net


def predict(net, X):
    with torch.no_grad():
        out = torch.cat([net(torch.from_numpy(X[i:i + 8192, -net.L:]).to(DEV)).cpu()
                         for i in range(0, len(X), 8192)]).numpy() * tw.SCALE
    if getattr(net, "swift", False):
        return np.clip(out[:, :NH], 0, None), np.clip(out[:, NH:].reshape(-1, NH, len(QLEVELS)), 0, None)
    if net.quant:
        out = np.sort(out.reshape(-1, NH, len(QLEVELS)), -1)             # fix quantile crossing
        return np.clip(out[..., 2], 0, None), np.clip(out, 0, None)
    return np.clip(out, 0, None), None


def latency_ms(net, X, n=256, reps=20):
    """Per-forecast CPU latency for a single-sample call (on-device setting)."""
    cpu = net.to("cpu")
    x = torch.from_numpy(X[:1, -net.L:])
    with torch.no_grad():
        for _ in range(3):
            cpu(x)
        t0 = time.perf_counter()
        for _ in range(reps):
            cpu(x)
    net.to(DEV)
    return (time.perf_counter() - t0) / reps * 1000


def n_params(net):
    return sum(p.numel() for p in net.parameters())
