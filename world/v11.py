"""월드 모델 v11: v10 + 설비 과거 이력 문맥(급변 빈도). python -m world.v11 [train|split|all]

v10 반분 판정 (2026-10-07): 독립 절반에서 흔들림 1.38·순변화 1.10·구분 0.14 통과, 급변 0.11 미통과 (A 절반 2.21) → 설비별 급변 빈도 차이를
  문맥 32샷으로 알 수 없음.
설계 (결과 보기 전 고정)
  추가 입력: 같은 흐름에서 그 구간 시작 직전 2,000샷(세션 경계 무관, 과거만)의 변수별 급변 비율(24)과 전체 급변 비율(1).
    급변 = 세션 안 |Δz| > 학습 흐름의 변수별 99.9% 분위수. 직전 이력이 200샷 미만이면 학습 흐름 전체 중앙값으로 채움
  구조·손실·유지 확률 사전값·설정값 유지 규칙은 v10과 같음. 입력 차원 5×24+2+25
  학습: 다른 설비 train 흐름, 2,000회(실측 입력만, DaD 없음 — v10에서 DaD 이후 나빠짐), 400회마다 체크포인트
  선택·판정: v10.split_select와 같은 반분(seed 42). 후보 1,200·1,600·2,000회를 A 절반에서 선택, B 절반에서 판정
결과: outputs/world/v11/
"""
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from . import v4, v9, v10
from .model import D, OUT as WOUT

HISTN, MINH = 2000, 200
IN11 = v9.IN + D + 1
v9.OUT = WOUT / "v11"
v9.ITERS, v9.CAND = 2000, (1200, 1600, 2000)
_TH = {}


def jump_thr():
    if "thr" not in _TH:
        df = pd.read_parquet(WOUT / "shots.parquet", columns=["stream", "session", "split"] + v9.ZC)
        tr = df[(df["split"] == "train") & ~df["stream"].str.startswith("OURS")]
        d = tr.groupby(["stream", "session"])[v9.ZC].diff().abs().to_numpy(); d[d >= 50] = np.nan
        _TH["thr"] = np.nanquantile(d, 0.999, axis=0).astype(np.float32)
    return _TH["thr"]


def hist_feats(z, m, sess):
    """흐름 전체(시간순) → 샷마다 '그 샷 직전 HISTN샷'의 변수별·전체 급변 비율 (과거만)."""
    thr = jump_thr()
    dz = np.abs(np.diff(z, axis=0, prepend=z[:1]))
    newsess = np.r_[True, sess[1:] != sess[:-1]]
    J = (dz > thr) & m & ~newsess[:, None]
    J = np.concatenate([J, J.any(1, keepdims=True)], 1).astype(np.float32)
    cs = np.vstack([np.zeros((1, J.shape[1]), np.float32), np.cumsum(J, 0)])
    idx = np.arange(len(z))
    lo = np.maximum(0, idx - HISTN)
    n = (idx - lo)[:, None].astype(np.float32)
    rate = (cs[idx] - cs[lo]) / np.maximum(n, 1)
    rate[(idx - lo) < MINH] = np.nan
    return rate


class WorldV11(v10.WorldV10):
    def __init__(self):
        super().__init__()
        self.base.gru = nn.GRU(IN11, v9.H, num_layers=2, batch_first=True)


_FILL = {}


def load_seqs(res, keep):
    df = pd.read_parquet(WOUT / "shots.parquet", columns=["stream", "session", "split", "ts", "gap_s"] + v9.ZC)
    out = []
    allh = []
    for st, g in df.groupby("stream", sort=False):
        z = g[v9.ZC].to_numpy(np.float32); m = ~np.isnan(z); z = np.nan_to_num(z)
        hf = hist_feats(z, m, g["session"].to_numpy())
        k = keep(g).to_numpy()
        gap = np.log1p(np.nan_to_num(g["gap_s"].to_numpy(np.float32), nan=0).clip(0, 1800))[:, None] / 7
        for ss in np.unique(g["session"].to_numpy()[k]):
            ix = np.where((g["session"].to_numpy() == ss) & k)[0]
            if len(ix) >= v9.CTX + 8:
                out.append((z[ix], m[ix], gap[ix], res[st], hf[ix]))
                allh.append(hf[ix])
    if "fill" not in _FILL:
        _FILL["fill"] = np.nanmedian(np.vstack(allh), 0)
    return out


def with_hist(x, h):
    h = np.where(np.isnan(h), _FILL.get("fill", 0.0), h).astype(np.float32)
    return np.concatenate([x, np.repeat(h[None], len(x), 0)], 1)


def batch(seqs, rng):
    xs, ys, ms, rs = [], [], [], []
    w = np.array([len(s[0]) for s in seqs], float)
    for i in rng.choice(len(seqs), v9.BATCH, p=w / w.sum()):
        z, m, gap, r, hf = seqs[i]
        a0 = rng.integers(0, max(1, len(z) - v9.L - 1))
        h0 = hf[a0]
        z, m, gap = z[a0:a0 + v9.L + 1], m[a0:a0 + v9.L + 1], gap[a0:a0 + v9.L + 1]
        start = np.zeros((len(z), 1), np.float32); start[0] = float(a0 == 0)
        x, zn, rn, _ = v9.build(z, m, gap, start, r)
        x = with_hist(x, h0)
        pad = v9.L + 1 - len(z)
        xs.append(np.pad(x[:-1], ((0, pad), (0, 0)))); ys.append(np.pad(zn[1:], ((0, pad), (0, 0))))
        mm = m[1:].copy(); mm[:v9.CTX - 1] = False
        ms.append(np.pad(mm, ((0, pad), (0, 0)))); rs.append(np.pad(np.repeat(rn[None], len(z) - 1, 0), ((0, pad), (0, 0)), constant_values=1))
    x, y, m, r = [torch.tensor(np.stack(v).astype(np.float32)) for v in (xs, ys, ms, rs)]
    prev = x[..., :D].clone()
    noise = (torch.rand_like(prev) < v9.v5.NOISE_P).float() * torch.sign(torch.randn_like(prev)) * r
    x[..., :D] = x[..., :D] + noise * (x[..., D:2 * D] == 0)
    return x, y, m, r, prev


def _init_worker():
    v9._SEQS = load_seqs(v4.stream_res(), lambda df: (df["split"] == "train") & ~df["stream"].str.startswith("OURS"))


def _make_batch(seed):
    return batch(v9._SEQS, np.random.default_rng(seed))


@torch.no_grad()
def rollout(model, s, n, rng):
    """v9.rollout과 같고, 입력 끝에 설비 이력 문맥(s['hist'])을 붙임."""
    from . import v5, v7
    gen = torch.Generator(); gen.manual_seed(int(rng.integers(1 << 31)))
    z0, m0, g0 = s["z"][:v9.CTX], s["m"][:v9.CTX], s["gap"][:v9.CTX, None]
    st = np.zeros((v9.CTX, 1), np.float32); st[0] = 1
    x, zn, rn, (c, sc) = v9.build(z0, m0, g0, st, s["r"])
    x = with_hist(x, s["hist"])
    out, h = model(torch.tensor(x[None]))
    msk = torch.tensor(m0[-1:].astype(np.float32))
    tail = torch.tensor(x[0, 3 * D + 2:])
    gap = float(np.median(g0[1:]))
    Z = [torch.tensor(v) for v in zn]
    zp = v7.sample(out, Z[-1][None], msk, gen)[0]
    for _ in range(n):
        Z.append(zp)
        a = torch.stack(Z[-v5.ANCH:]).median(0).values
        inp = torch.cat([zp, 1 - msk[0], torch.tensor([gap, 0.0]), a, tail]).float()[None, None]
        out, h = model(inp, h)
        zp = v7.sample(out, zp[None], msk, gen)[0]
    Zn = torch.stack(Z).numpy()
    const = (np.abs(np.diff(z0, axis=0)) < s["r"] / 2).all(0)
    Zn[v9.CTX:, const] = Zn[v9.CTX - 1, const]
    return np.where(m0[-1], Zn * sc + c, 0).astype(np.float32)


def add_hist(S, df):
    """평가 시작점마다 그 세션 시작 직전 HISTN샷의 이력 문맥."""
    hf_by = {}
    for st, g in df.groupby("stream", sort=False):
        z = g[v9.ZC].to_numpy(np.float32); m = ~np.isnan(z)
        hf_by[st] = (g["session"].to_numpy(), hist_feats(np.nan_to_num(z), m, g["session"].to_numpy()))
    for s in S:
        sess, hf = hf_by[s["stream"]]
        i0 = np.where(sess == s["session"])[0][0]
        s["hist"] = hf[i0]
    return S


v9.WorldV9 = WorldV11
v9.load_seqs, v9.batch, v9._init_worker, v9._make_batch, v9.rollout = load_seqs, batch, _init_worker, _make_batch, rollout


def split():
    """v10.split_select와 같은 반분, 이력 문맥 포함."""
    from . import v8
    rng = np.random.default_rng(v9.SEED)
    df = pd.read_parquet(WOUT / "shots.parquet", columns=["stream", "session", "split", "gap_s"] + v9.ZC)
    va = df[df["split"] == "val"]
    d = va.groupby(["stream", "session"])[v9.ZC].diff().abs().to_numpy(); d[d >= 50] = np.nan
    dthr = np.nanquantile(d, 0.999, axis=0)
    streams = sorted(va["stream"].unique())
    A = set(rng.choice(streams, len(streams) // 2, replace=False))
    res = v4.stream_res()
    load_seqs(res, lambda g: (g["split"] == "train") & ~g["stream"].str.startswith("OURS"))   # 채움값(_FILL)
    halves = {}
    orig = v8.session_starts

    def starts_with_session(dfx, min_len=92):
        out = []
        for (st, ss), g in dfx.groupby(["stream", "session"], sort=False):
            if len(g) >= min_len:
                g = g.iloc[:32 + 300]
                z = g[v9.ZC].to_numpy(np.float32)
                out.append({"stream": st, "session": ss, "z": np.nan_to_num(z), "m": ~np.isnan(z),
                            "gap": np.log1p(np.nan_to_num(g["gap_s"].to_numpy(np.float32), nan=0).clip(0, 1800)) / 7})
        return out
    for half, keep in (("A", lambda s: s in A), ("B", lambda s: s not in A)):
        S = starts_with_session(va[va["stream"].map(keep)])
        S = [S[i] for i in rng.choice(len(S), min(40, len(S)), replace=False)]
        for s in S:
            s["r"] = res[s["stream"]]
        halves[half] = add_hist(S, va)
    rows = []
    for it in v9.CAND:
        r = {"half": "A(선택)", "iter": it, **v9.evaluate(halves["A"], v9.load9(it), rng, dthr)}
        rows.append(r); print(r, flush=True)
    t = pd.DataFrame(rows)
    best = int(t.loc[t["score"].idxmin(), "iter"])
    rb = {"half": "B(판정)", "iter": best, **v9.evaluate(halves["B"], v9.load9(best), rng, dthr)}
    print("B 판정:", rb, flush=True)
    pd.concat([t, pd.DataFrame([rb])]).to_csv(v9.OUT / "split_select.csv", index=False)


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else "all"
    if step in ("train", "all"):
        v9.train()
    if step in ("split", "all"):
        split()
