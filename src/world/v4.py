"""월드 모델 v4: 데이터 지식을 구조로 넣은 학습형 공정 시뮬레이터. python -m src.world.v4 [train|gate] [--iters=N] [--resume]

v2·v3의 실패 진단 (2026-10-07, bench.sim gate + 한 걸음 통계)
  - 실측 한 걸음 변화의 24~86%가 정확히 0 (기록 해상도) ↔ 생성은 1% (연속 출력)
  - 실측 한 걸음 변화의 자기상관 −0.25~−0.5 (설정값 주변으로 되돌아옴) ↔ 생성 ≈ 0 (평균 = 직전 샷 + 변화 → 무작위 보행)
  - 300샷 뒤 순변화: 실측 0~0.7z ↔ 생성 4~10z
설계 (결과 보기 전 고정)
  입력   : 직전 샷 z(24), 결측 표시(24), log 간격, 세션 시작, 세션 기준값 a_t(24) = 그 세션에서 지금까지 본 샷(최대 처음 32샷)의 중앙값
  평균   : μ_k = a_t + OFF·tanh(f_k(h))  (세션 기준값 + 상한 있는 편차, OFF = 8z). '직전 샷 + 변화'를 쓰지 않아 무작위 보행이 구조적으로 막힘
           (데이터 지식: 변동의 대부분은 세션 사이, 세션 안에서는 설정값 주변을 돎 — 07 문서 η²)
  출력   : 5성분 혼합 정규분포를 기록 해상도 칸으로 이산화한 우도 P(z ∈ [z − r/2, z + r/2]) (PixelCNN++의 이산화 혼합 우도와 같은 방식)
           r = 변수별 기록 해상도(z 단위, 흐름별). 변화 0이 자연스럽게 나오고 표준편차 하한이 필요 없음
           오염 성분: 변수마다 1% N(0, 30) (v2와 같음)
  학습   : train 분할 세션의 64샷 구간, 배치 256, Adam 1e-3, 최대 3,000회, 200회마다 검증(이산화 NLL) → 최소 체크포인트
  생성   : 성분 → 정규 샘플 → 원값 공간에서 기록 해상도로 반올림 (bench.sim과 같은 원값 변환)
  판정   : bench.sim gate와 같은 현실성 기준 (G1 흔들림, G2 경고율 3종, G3 급변율, 모두 0.5~2배)
결과: outputs/world/v4/{ckpt, train_log.csv, gate.csv}
"""
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.config import FEATS, SEED
from .data import TEST_START, resolution
from .model import D, DEV, OUT as WOUT, EPS, OUT_SD

OUT = WOUT / "v4"
ZC = [f"z_{c}" for c in FEATS]
K, H, L, BATCH, LR, OFF, ANCH = 5, 128, 64, 256, 1e-3, 8.0, 32
ITERS, EVAL_EVERY = 3000, 200


# ---------------------------------------------------------------- 데이터
def stream_res() -> dict:
    """흐름별 변수별 기록 해상도 (z 단위) = res / max(MAD×1.4826, res). world.data와 같은 기준 구간."""
    df = pd.read_parquet(WOUT / "shots.parquet", columns=["stream", "ts"] + FEATS)
    out = {}
    for st, g in df.groupby("stream"):
        ref = g[g["ts"] < TEST_START] if st.startswith("OURS") else g
        R = ref[FEATS].to_numpy(float)
        res = np.array([resolution(R[:, j]) for j in range(D)])
        mad = np.maximum(np.median(np.abs(R - np.median(R, 0)), 0) * 1.4826, res)
        out[st] = (res / mad).astype(np.float32)
    return out


def anchors(z: np.ndarray, m: np.ndarray) -> np.ndarray:
    """a_t = 처음 min(t+1, ANCH)샷의 변수별 중앙값 (결측 제외)."""
    zz = np.where(m, z, np.nan)
    a = np.empty_like(z)
    for t in range(len(z)):
        a[t] = np.nanmedian(zz[:min(t + 1, ANCH)], 0)
    return np.nan_to_num(a)


def load(split: str, res: dict):
    df = pd.read_parquet(WOUT / "shots.parquet", columns=["stream", "session", "split", "gap_s"] + ZC)
    df = df[df["split"] == split]
    seqs = []
    for (st, _), g in df.groupby(["stream", "session"], sort=False):
        if len(g) < 8:
            continue
        z = g[ZC].to_numpy(np.float32)
        m = ~np.isnan(z)
        z = np.nan_to_num(z)
        gap = np.log1p(np.nan_to_num(g["gap_s"].to_numpy(np.float32), nan=0).clip(0, 1800))[:, None] / 7
        start = np.zeros((len(g), 1), np.float32); start[0] = 1
        a = anchors(z, m)
        x = np.concatenate([z, (~m).astype(np.float32), gap, start, a], 1).astype(np.float32)
        seqs.append((x, z, m, np.repeat(res[st][None], len(g), 0)))
    return seqs


# ---------------------------------------------------------------- 모델
class WorldV4(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(3 * D + 2, H, num_layers=2, batch_first=True)
        self.head = nn.Linear(H, K + 2 * K * D)

    def forward(self, x, h=None):
        o, h = self.gru(x, h)
        p = self.head(o)
        logit = p[..., :K]
        a = x[..., 2 * D + 2:3 * D + 2].unsqueeze(-2)
        mu = a + OFF * torch.tanh(p[..., K:K + K * D].reshape(*p.shape[:-1], K, D))
        log_sd = p[..., K + K * D:].reshape(*p.shape[:-1], K, D).clamp(-7, 4)
        return logit, mu, log_sd, h


def disc_nll(logit, mu, log_sd, y, m, r):
    """이산화 혼합 우도: 칸 [y − r/2, y + r/2]의 확률. 오염 성분 포함. 반환: 샷별 NLL."""
    y, m, r = y.unsqueeze(-2), m.unsqueeze(-2), r.unsqueeze(-2)
    sd = log_sd.exp()
    nrm = torch.distributions.Normal(mu, sd)
    p_in = (nrm.cdf(y + r / 2) - nrm.cdf(y - r / 2)).clamp_min(1e-12)
    wide = torch.distributions.Normal(torch.zeros_like(y), torch.full_like(y, OUT_SD))
    p_out = (wide.cdf(y + r / 2) - wide.cdf(y - r / 2)).clamp_min(1e-12)
    lp = torch.log((1 - EPS) * p_in + EPS * p_out)
    lp = (lp * m).sum(-1)
    return -torch.logsumexp(torch.log_softmax(logit, -1) + lp, -1)


def batch(seqs, rng):
    xs, ys, ms, rs = [], [], [], []
    w = np.array([len(s[0]) for s in seqs], float)
    for i in rng.choice(len(seqs), BATCH, p=w / w.sum()):
        x, z, m, r = seqs[i]
        if len(x) > L + 1:
            a0 = rng.integers(0, len(x) - L - 1)
            x, z, m, r = x[a0:a0 + L + 1], z[a0:a0 + L + 1], m[a0:a0 + L + 1], r[a0:a0 + L + 1]
        pad = L - (len(x) - 1)
        xs.append(np.pad(x[:-1], ((0, pad), (0, 0)))); ys.append(np.pad(z[1:], ((0, pad), (0, 0))))
        ms.append(np.pad(m[1:], ((0, pad), (0, 0)))); rs.append(np.pad(r[1:], ((0, pad), (0, 0)), constant_values=1))
    return [torch.tensor(np.stack(v).astype(np.float32)) for v in (xs, ys, ms, rs)]


@torch.no_grad()
def val_nll(model, seqs, n=150):
    tot = nv = 0.0
    for x, z, m, r in seqs[:n]:
        out = model(torch.tensor(x[None, :-1], device=DEV))
        nll = disc_nll(*out[:3], torch.tensor(z[None, 1:], device=DEV), torch.tensor(m[None, 1:].astype(np.float32), device=DEV),
                       torch.tensor(r[None, 1:], device=DEV))
        tot += nll.sum().item(); nv += m[1:].sum()
    return tot / nv


def train(iters=ITERS, resume=False):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "ckpt").mkdir(exist_ok=True)
    torch.manual_seed(SEED); rng = np.random.default_rng(SEED)
    res = stream_res()
    tr, va = load("train", res), load("val", res)
    print(f"학습 세션 {len(tr)}, 검증 세션 {len(va)}", flush=True)
    model = WorldV4().to(DEV)
    opt = torch.optim.Adam(model.parameters(), LR)
    start, log = 0, []
    if resume and (OUT / "ckpt" / "latest.pt").exists():
        s = torch.load(OUT / "ckpt" / "latest.pt", weights_only=False)
        model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"]); start, log, rng = s["it"], s["log"], s["rng"]
    t0, run = time.time(), []
    for it in range(start + 1, iters + 1):
        x, y, m, r = (t.to(DEV) for t in batch(tr, rng))
        logit, mu, ls, _ = model(x)
        ok = (m.sum(-1) > 0)
        loss = (disc_nll(logit, mu, ls, y, m, r) * ok).sum() / m.sum()
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        run.append(loss.item())
        if it % EVAL_EVERY == 0:
            model.eval(); v = val_nll(model, va); model.train()
            log.append({"iter": it, "min": round((time.time() - t0) / 60, 1), "train_nll_var": float(np.mean(run)), "val_nll_var": v}); run = []
            pd.DataFrame(log).to_csv(OUT / "train_log.csv", index=False)
            print(log[-1], flush=True)
            st = {"model": model.state_dict(), "opt": opt.state_dict(), "it": it, "log": log, "rng": rng}
            torch.save(st, OUT / "ckpt" / f"iter_{it}.pt"); torch.save(st, OUT / "ckpt" / "latest.pt")


def best():
    log = pd.read_csv(OUT / "train_log.csv")
    it = int(log.loc[log["val_nll_var"].idxmin(), "iter"])
    m = WorldV4(); m.load_state_dict(torch.load(OUT / "ckpt" / f"iter_{it}.pt", weights_only=False, map_location="cpu")["model"]); m.eval()
    return m, it


@torch.no_grad()
def rollout(model, s, n, rng):
    """실측 앞 HIST샷 → n샷 생성 (z). s: bench.sim.starts의 원소."""
    from src.simulator.streams import HIST
    z0, m0 = s["z"][:HIST], s["m"][:HIST]
    a0 = anchors(z0, m0)
    st = np.zeros((HIST, 1), np.float32); st[0] = 1
    x = np.concatenate([z0, (~m0).astype(np.float32), s["gap"][:HIST, None], st, a0], 1).astype(np.float32)
    _, _, _, h = model(torch.tensor(x[None]))
    anchor = a0[-1]                                     # 처음 32샷 중앙값으로 고정 (ANCH = HIST)
    gap, msk = float(np.median(s["gap"][1:HIST])), m0[-1]
    last = torch.tensor(x[None, -1:])
    Z = [*z0]
    for _ in range(n):
        logit, mu, ls, h = model(last, h)
        w = torch.softmax(logit[0, 0], -1).numpy()
        k = rng.choice(K, p=w)
        z = np.where(msk, mu[0, 0, k].numpy() + ls[0, 0, k].exp().numpy() * rng.normal(size=D), 0).clip(-50, 50).astype(np.float32)
        Z.append(z)
        last = torch.tensor(np.concatenate([z, (~msk).astype(np.float32), [gap, 0.0], anchor]).astype(np.float32)[None, None])
    return np.array(Z, np.float32)




def gate():
    """bench.sim gate와 같은 현실성 기준 + 한 걸음 진단(변화 0 비율, 변화 자기상관, 300샷 순변화)."""
    from src.simulator import detectors as det
    from src.simulator.streams import CYC, HIST, HOR, REPS, jump_thr, kappa, ours, quantize_z, seg_stats, starts, to_raw, z_stats
    rng = np.random.default_rng(SEED)
    df = ours(); stats = z_stats(df); dthr = jump_thr()
    S = starts(df)
    dets = {p: {n: det.load(n, p) for n in det.REGISTRY} for p in ("CN7", "RG3")}
    model, it = best()
    print(f"v4 체크포인트 iter {it}")
    rows, diag, segs = [], [], []
    for si, s in enumerate(S):
        n = min(HOR, len(s["z"]) - HIST)
        for kind in ("replay", "v4"):
            for r in range(1 if kind == "replay" else REPS):
                if kind == "replay":
                    z, mm = s["z"][:HIST + n].copy(), s["m"][:HIST + n]
                else:
                    z = rollout(model, s, n, rng)
                    z[HIST:] = quantize_z(z, stats, s["product"])[HIST:]
                    mm = np.repeat(s["m"][HIST - 1:HIST], HIST + n, 0)
                sp, jp, wn = seg_stats(z, mm, to_raw(z, stats, s["product"]), dets[s["product"]], dthr)
                rows.append({"start": si, "product": s["product"], "sim": kind, "rep": r, "n": n, "jump": jp.mean(),
                             **{f"spread_{FEATS[CYC[j]]}": v for j, v in enumerate(sp)}, **{f"warn_{k}": v.mean() for k, v in wn.items()}})
                segs.append((s["product"], kind, z[HIST:, CYC]))
                dz = np.diff(z[HIST - 1:, CYC], axis=0)
                diag.append({"product": s["product"], "sim": kind, "zero": float((np.abs(dz) < 1e-6).mean()),
                             "ac1": float(np.nanmean([np.corrcoef(dz[1:, j], dz[:-1, j])[0, 1] for j in range(dz.shape[1]) if dz[:, j].std() > 0])),
                             "net": float(np.median(np.abs(z[-1, CYC] - z[HIST - 1, CYC])))})
    d = pd.DataFrame(rows)
    spc = [c for c in d if c.startswith("spread_")]
    res = []
    for p, g in d.groupby("product"):
        w = lambda x, c: np.average(x[c], weights=x["n"])
        real, s_ = g[g["sim"] == "replay"], g[g["sim"] == "v4"]
        row = {"product": p, "sim": "v4", "G1_spread_ratio": (s_[spc].median() / real[spc].median().replace(0, np.nan)).median(),
               "G3_jump_ratio": w(s_, "jump") / w(real, "jump")}
        for k in det.REGISTRY:
            rw = w(real, f"warn_{k}")
            row[f"G2_{k}_ratio"] = w(s_, f"warn_{k}") / rw if rw > 0 else np.nan
        ratios = [row["G1_spread_ratio"], row["G3_jump_ratio"]] + [row[f"G2_{k}_ratio"] for k in det.REGISTRY if np.isfinite(row[f"G2_{k}_ratio"])]
        row["pass"] = all(0.5 <= r <= 2 for r in ratios)
        res.append(row)
    t = pd.DataFrame(res)
    t.to_csv(OUT / "gate.csv", index=False)
    dg = pd.DataFrame(diag).groupby(["product", "sim"]).mean().round(3)
    dg.to_csv(OUT / "gate_diag.csv")
    disc = discriminative(segs)
    t = t.merge(disc, on="product")
    t.to_csv(OUT / "gate.csv", index=False)
    pd.set_option("display.width", 250)
    print("[현실성 기준] v4/실측 비율 + 구분 점수(|정확도 − 0.5|, 0이면 구분 불가)"); print(t.round(3).to_string(index=False))
    print("[한 걸음 진단] 변화 0 비율, 변화 자기상관, 300샷 순변화 중앙값"); print(dg.to_string())



def seg_features(z: np.ndarray) -> np.ndarray:
    """64샷 구간 특징 (변수별): 한 걸음 변화 0 비율, |변화| 평균, 표준편차, 변화 자기상관, 구간 내 최대 이탈."""
    dz = np.diff(z, axis=0)
    ac = [np.corrcoef(dz[1:, j], dz[:-1, j])[0, 1] if dz[:, j].std() > 0 else 0.0 for j in range(z.shape[1])]
    return np.concatenate([(np.abs(dz) < 1e-6).mean(0), np.abs(dz).mean(0), z.std(0), np.nan_to_num(ac),
                           np.abs(z - np.median(z, 0)).max(0)])


def discriminative(segs, W=64):
    """TimeGAN식 구분 점수: 실측/생성 64샷 구간을 특징 기반 분류기(그래디언트 부스팅)로 5분할 교차검증. 시작 세션 단위로 묶어 분할."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import GroupKFold, cross_val_score
    out = []
    for prod in sorted({p for p, _, _ in segs}):
        X, y, grp = [], [], []
        gi = 0
        for p, kind, z in segs:
            if p != prod:
                continue
            gi += kind == "replay"
            for a in range(0, len(z) - W + 1, W):
                X.append(seg_features(z[a:a + W])); y.append(kind == "replay"); grp.append(gi)
        X, y = np.array(X), np.array(y)
        acc = cross_val_score(HistGradientBoostingClassifier(random_state=SEED), X, y, groups=grp, cv=GroupKFold(5), scoring="balanced_accuracy").mean()
        out.append({"product": prod, "disc_score": abs(acc - 0.5), "real_windows": int(y.sum()), "sim_windows": int((~y).sum())})
    return pd.DataFrame(out)


if __name__ == "__main__":
    if "train" in sys.argv:
        it = int(next((a.split("=")[1] for a in sys.argv if a.startswith("--iters=")), ITERS))
        train(it, "--resume" in sys.argv)
    if "gate" in sys.argv:
        gate()
