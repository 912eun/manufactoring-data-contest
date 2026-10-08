"""월드 모델 v5: v4 + '유지/이동' 상태 + 이동 기준값 + 입력 잡음. python -m src.world.v5 [train|gate] [--iters=N]

v4 결과 (2026-10-07): 순변화 0.25~0.32z(실측 0.13~0.14, v2는 4~10) · 변화 자기상관 −0.47(실측 −0.29~−0.36)로 표류는 해결.
  그러나 변화 0 비율 18~33%(실측 42~49%), 급변율 0~0.07배, 구분 점수 0.44~0.49 → 미통과.
  원인 진단: (1) 매 샷 기준값 주변에서 새로 뽑아 '같은 칸에 머무는' 성질이 없음 (2) 기준값이 처음 32샷으로 고정돼 세션 안 설정 변화를 못 따라감
설계 (결과 보기 전 고정, 근거: 문헌 조사 2026-10-07)
  변수별 2상태 (zero-inflated / 레짐 방식: DreamerV3 이산 출력, rSLDS·RED-SDS 레짐)
    유지 : z_t = z_{t-1} (확률 π_j, GRU 출력 sigmoid)
    이동 : v4와 같은 이산화 혼합 분포, 평균 = 기준값 a_t + 상한 있는 편차
    우도 : π·1[|z_t − z_{t−1}| < r/2] + (1 − π)·P_이산화(z_t)
  기준값 a_t = 직전 32샷(세션 안, 결측 제외) 이동 중앙값 → 세션 안 설정 계단을 따라감 (급변 뒤 기준값 갱신)
  입력 잡음 (Sanchez-Gonzalez et al. 2020): 학습 때 입력 z에 변수별 확률 0.1로 ±1 해상도 칸 잡음
  학습: 최대 5,000회, 200회마다 검증 이산화 NLL 최소 체크포인트. 나머지는 v4와 같음
  생성: 유지 여부 → (이동이면) 성분·정규 샘플 → 원값 해상도 반올림. 기준값은 생성값으로 이동 중앙값 갱신
  판정: world.v4.gate와 같은 현실성 기준 + 한 걸음 진단 + 구분 점수
결과: outputs/world/v5/
"""
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.config import SEED
from . import v4
from .model import D, DEV, EPS, OUT_SD, OUT as WOUT

OUT = WOUT / "v5"
K, H, L, BATCH, LR, OFF, ANCH = 5, 128, 64, 256, 1e-3, 8.0, 32
ITERS, EVAL_EVERY, NOISE_P = 5000, 200, 0.1


def anchors(z, m):
    zz = np.where(m, z, np.nan)
    a = np.empty_like(z)
    for t in range(len(z)):
        a[t] = np.nanmedian(zz[max(0, t + 1 - ANCH):t + 1], 0)
    return np.nan_to_num(a)


def load(split, res):
    v4.anchors = anchors                        # v4.load가 이동 기준값을 쓰도록
    return v4.load(split, res)


class WorldV5(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(3 * D + 2, H, num_layers=2, batch_first=True)
        self.head = nn.Linear(H, K + 2 * K * D + D)

    def forward(self, x, h=None):
        o, h = self.gru(x, h)
        p = self.head(o)
        logit = p[..., :K]
        a = x[..., 2 * D + 2:3 * D + 2].unsqueeze(-2)
        mu = a + OFF * torch.tanh(p[..., K:K + K * D].reshape(*p.shape[:-1], K, D))
        log_sd = p[..., K + K * D:K + 2 * K * D].reshape(*p.shape[:-1], K, D).clamp(-7, 4)
        stay = p[..., K + 2 * K * D:]                                  # 유지 로짓 (변수별)
        return logit, mu, log_sd, stay, h


def nll(logit, mu, log_sd, stay, prev, y, m, r):
    """변수별 유지/이동 혼합. 이동 분포는 성분 공유 혼합이라, 변수별 유지 확률을 성분 안에서 결합한다."""
    y_, m_, r_, prev_ = y.unsqueeze(-2), m.unsqueeze(-2), r.unsqueeze(-2), prev.unsqueeze(-2)
    nrm = torch.distributions.Normal(mu, log_sd.exp())
    p_in = (nrm.cdf(y_ + r_ / 2) - nrm.cdf(y_ - r_ / 2)).clamp_min(1e-12)
    wide = torch.distributions.Normal(torch.zeros_like(y_), torch.full_like(y_, OUT_SD))
    p_out = (wide.cdf(y_ + r_ / 2) - wide.cdf(y_ - r_ / 2)).clamp_min(1e-12)
    p_move = (1 - EPS) * p_in + EPS * p_out
    pi = torch.sigmoid(stay).unsqueeze(-2)
    same = ((y_ - prev_).abs() < r_ / 2).float()
    lp = torch.log(pi * same + (1 - pi) * p_move + 1e-12)
    lp = (lp * m_).sum(-1)
    return -torch.logsumexp(torch.log_softmax(logit, -1) + lp, -1)


def batch(seqs, rng):
    x, y, m, r = v4.batch(seqs, rng)
    prev = x[..., :D].clone()                                          # 깨끗한 직전 값 (유지 판정용)
    noise = (torch.rand_like(prev) < NOISE_P).float() * torch.sign(torch.randn_like(prev)) * r
    x = x.clone(); x[..., :D] = x[..., :D] + noise * (x[..., D:2 * D] == 0)
    return x, y, m, r, prev


@torch.no_grad()
def val_nll(model, seqs, n=150):
    tot = nv = 0.0
    for x, z, m, r in seqs[:n]:
        logit, mu, ls, stay, _ = model(torch.tensor(x[None, :-1], device=DEV))
        out = nll(logit, mu, ls, stay, torch.tensor(z[None, :-1], device=DEV), torch.tensor(z[None, 1:], device=DEV),
                  torch.tensor(m[None, 1:].astype(np.float32), device=DEV), torch.tensor(r[None, 1:], device=DEV))
        tot += out.sum().item(); nv += m[1:].sum()
    return tot / nv


def train(iters=ITERS):
    OUT.mkdir(parents=True, exist_ok=True); (OUT / "ckpt").mkdir(exist_ok=True)
    torch.manual_seed(SEED); rng = np.random.default_rng(SEED)
    res = v4.stream_res()
    tr, va = load("train", res), load("val", res)
    print(f"학습 세션 {len(tr)}, 검증 세션 {len(va)}", flush=True)
    model = WorldV5().to(DEV)
    opt = torch.optim.Adam(model.parameters(), LR)
    log, t0, run = [], time.time(), []
    for it in range(1, iters + 1):
        x, y, m, r, prev = (t.to(DEV) for t in batch(tr, rng))
        logit, mu, ls, stay, _ = model(x)
        loss = (nll(logit, mu, ls, stay, prev, y, m, r) * (m.sum(-1) > 0)).sum() / m.sum()
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        run.append(loss.item())
        if it % EVAL_EVERY == 0:
            model.eval(); v = val_nll(model, va); model.train()
            log.append({"iter": it, "min": round((time.time() - t0) / 60, 1), "train_nll_var": float(np.mean(run)), "val_nll_var": v}); run = []
            pd.DataFrame(log).to_csv(OUT / "train_log.csv", index=False)
            print(log[-1], flush=True)
            torch.save({"model": model.state_dict(), "it": it}, OUT / "ckpt" / f"iter_{it}.pt")


def best():
    log = pd.read_csv(OUT / "train_log.csv")
    it = int(log.loc[log["val_nll_var"].idxmin(), "iter"])
    m = WorldV5(); m.load_state_dict(torch.load(OUT / "ckpt" / f"iter_{it}.pt", weights_only=False, map_location="cpu")["model"]); m.eval()
    return m, it


@torch.no_grad()
def rollout(model, s, n, rng):
    from src.simulator.streams import HIST
    z0, m0 = s["z"][:HIST], s["m"][:HIST]
    a0 = anchors(z0, m0)
    st = np.zeros((HIST, 1), np.float32); st[0] = 1
    x = np.concatenate([z0, (~m0).astype(np.float32), s["gap"][:HIST, None], st, a0], 1).astype(np.float32)
    _, _, _, _, h = model(torch.tensor(x[None]))
    gap, msk = float(np.median(s["gap"][1:HIST])), m0[-1]
    last = torch.tensor(x[None, -1:])
    Z = [*z0]
    for _ in range(n):
        logit, mu, ls, stay, h = model(last, h)
        k = rng.choice(K, p=torch.softmax(logit[0, 0], -1).numpy())
        move = mu[0, 0, k].numpy() + ls[0, 0, k].exp().numpy() * rng.normal(size=D)
        keep = rng.random(D) < torch.sigmoid(stay[0, 0]).numpy()
        z = np.where(msk, np.where(keep, Z[-1], move), 0).clip(-50, 50).astype(np.float32)
        Z.append(z)
        a = np.median(np.array(Z[-ANCH:]), 0).astype(np.float32)
        last = torch.tensor(np.concatenate([z, (~msk).astype(np.float32), [gap, 0.0], a]).astype(np.float32)[None, None])
    return np.array(Z, np.float32)


def gate():
    v4.OUT, v4.best, v4.rollout = OUT, best, rollout                   # v4의 판정 코드를 그대로 사용
    v4.gate()


if __name__ == "__main__":
    if "train" in sys.argv:
        train(int(next((a.split("=")[1] for a in sys.argv if a.startswith("--iters=")), ITERS)))
    if "gate" in sys.argv:
        gate()
