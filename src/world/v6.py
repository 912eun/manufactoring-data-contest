"""월드 모델 v6: v5 + 변수별 혼합 성분. python -m src.world.v6 [train|gate]

v5 결과 (2026-10-07): 변화 0 비율·변화 자기상관은 실측과 일치(0.42/0.49, −0.34/−0.36). 그러나 64샷 구간 최대 이탈이 실측의 2~9배,
  표준편차 약 2배, 구분 점수 0.46~0.50. 원인 진단: 혼합 성분 가중치가 24변수에 공유돼, 한 변수의 큰 움직임을 설명하려고 넓은 성분이
  뽑히면 모든 변수에 넓은 잡음이 들어감.
설계 (결과 보기 전 고정): v5와 같고 성분 로짓만 변수별(K × 24). 나머지(유지/이동, 이동 기준값, 입력 잡음, 5,000회, 판정)는 같음
결과: outputs/world/v6/
"""
import sys

import numpy as np
import torch
import torch.nn as nn

from . import v4, v5
from .model import D, EPS, OUT_SD, OUT as WOUT

K, H = v5.K, v5.H
v5.OUT = WOUT / "v6"


class WorldV6(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(3 * D + 2, H, num_layers=2, batch_first=True)
        self.head = nn.Linear(H, K * D + 2 * K * D + D)

    def forward(self, x, h=None):
        o, h = self.gru(x, h)
        p = self.head(o)
        logit = p[..., :K * D].reshape(*p.shape[:-1], K, D)            # 변수별 성분 로짓
        a = x[..., 2 * D + 2:3 * D + 2].unsqueeze(-2)
        mu = a + v5.OFF * torch.tanh(p[..., K * D:2 * K * D].reshape(*p.shape[:-1], K, D))
        log_sd = p[..., 2 * K * D:3 * K * D].reshape(*p.shape[:-1], K, D).clamp(-7, 4)
        stay = p[..., 3 * K * D:]
        return logit, mu, log_sd, stay, h


def nll(logit, mu, log_sd, stay, prev, y, m, r):
    y_, r_ = y.unsqueeze(-2), r.unsqueeze(-2)
    nrm = torch.distributions.Normal(mu, log_sd.exp())
    p_in = (nrm.cdf(y_ + r_ / 2) - nrm.cdf(y_ - r_ / 2)).clamp_min(1e-12)
    wide = torch.distributions.Normal(torch.zeros_like(y_), torch.full_like(y_, OUT_SD))
    p_out = (wide.cdf(y_ + r_ / 2) - wide.cdf(y_ - r_ / 2)).clamp_min(1e-12)
    p_move = ((torch.softmax(logit, -2) * ((1 - EPS) * p_in + EPS * p_out)).sum(-2))   # 변수별 혼합
    pi = torch.sigmoid(stay)
    same = ((y - prev).abs() < r / 2).float()
    lp = torch.log(pi * same + (1 - pi) * p_move + 1e-12)
    return -(lp * m).sum(-1)


@torch.no_grad()
def rollout(model, s, n, rng):
    from src.simulator.streams import HIST
    z0, m0 = s["z"][:HIST], s["m"][:HIST]
    a0 = v5.anchors(z0, m0)
    st = np.zeros((HIST, 1), np.float32); st[0] = 1
    x = np.concatenate([z0, (~m0).astype(np.float32), s["gap"][:HIST, None], st, a0], 1).astype(np.float32)
    *_, h = model(torch.tensor(x[None]))
    gap, msk = float(np.median(s["gap"][1:HIST])), m0[-1]
    last = torch.tensor(x[None, -1:])
    Z = [*z0]
    for _ in range(n):
        logit, mu, ls, stay, h = model(last, h)
        w = torch.softmax(logit[0, 0], 0).numpy()                      # (K, D)
        k = np.array([rng.choice(K, p=w[:, j] / w[:, j].sum()) for j in range(D)])
        move = mu[0, 0].numpy()[k, np.arange(D)] + ls[0, 0].exp().numpy()[k, np.arange(D)] * rng.normal(size=D)
        keep = rng.random(D) < torch.sigmoid(stay[0, 0]).numpy()
        z = np.where(msk, np.where(keep, Z[-1], move), 0).clip(-50, 50).astype(np.float32)
        Z.append(z)
        a = np.median(np.array(Z[-v5.ANCH:]), 0).astype(np.float32)
        last = torch.tensor(np.concatenate([z, (~msk).astype(np.float32), [gap, 0.0], a]).astype(np.float32)[None, None])
    return np.array(Z, np.float32)


v5.WorldV5, v5.nll, v5.rollout = WorldV6, nll, rollout

if __name__ == "__main__":
    if "train" in sys.argv:
        v5.train()
    if "gate" in sys.argv:
        v4.OUT, v4.best, v4.rollout = v5.OUT, v5.best, rollout
        v4.gate()
