"""월드 모델 v7: v6 + 급변 레짐 + DaD식 여러 걸음 학습. python -m src.world.v7 [train|gate]

v6 결과 (2026-10-07): 흔들림 1.5~2배, AE 경고 2.6배(CN7), 구분 점수 0.41~0.46, 변화 0 비율·자기상관 일치.
  남은 문제: 급변 ≈ 0(0~0.19배), 300샷 순변화 0.47z(실측 0.13~0.14), 사출속도 규칙 경고 3.7~4배.
설계 (결과 보기 전 고정, 근거: 문헌 조사 2026-10-07)
  급변 레짐 (rSLDS·RED-SDS식 사건 상태): 샷마다 사건 확률 e_t (GRU → sigmoid, 초기 편향 −6).
    p(샷) = (1 − e)·Π_j p_평상시,j + e·Π_j p_사건,j,  p_사건,j = 이산화 N(a_j + 8·tanh(o_j), exp(s_j)) (변수별, 넓게 학습)
    → 평상시에는 변수별 독립 작은 움직임(v6), 사건 때는 여러 변수가 함께 크게 움직임
  DaD식 여러 걸음 학습 (Venkatraman et al. 2015; Bengio et al. 2015): 64샷 구간에서 앞 48샷은 실측 입력, 뒤 16샷은 모델이 생성한 값을
    입력(기준값도 생성값 포함 이동 중앙값)으로 넣고 실제 다음 값의 NLL을 학습. 손실 = 실측 입력 NLL + 생성 입력 NLL
    (속도 때문에 배치 256 중 64구간만, 실행 전 조정: 32샷·256구간은 반복당 약 4초)
  학습: v6 최적 체크포인트에서 시작, 2,000회, 200회마다 검증(실측 입력 이산화 NLL) → 최소 체크포인트. 입력 잡음은 v5와 같음
  판정: world.v4.gate와 같은 현실성 기준 + 한 걸음 진단 + 구분 점수
결과: outputs/world/v7/
"""
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.config import SEED
from . import v4, v5, v6
from .model import D, DEV, EPS, OUT_SD, OUT as WOUT

OUT = WOUT / "v7"
K, H, ITERS, EVAL_EVERY, HALF, DAD_B = v5.K, v5.H, 2000, 200, 48, 64


class WorldV7(nn.Module):
    def __init__(self):
        super().__init__()
        self.base = v6.WorldV6()
        self.event = nn.Linear(H, 1 + 2 * D)
        nn.init.zeros_(self.event.weight); nn.init.constant_(self.event.bias, 0.0); self.event.bias.data[0] = -6.0

    def forward(self, x, h=None):
        o, h = self.base.gru(x, h)
        p = self.base.head(o)
        logit = p[..., :K * D].reshape(*p.shape[:-1], K, D)
        a = x[..., 2 * D + 2:3 * D + 2]
        mu = a.unsqueeze(-2) + v5.OFF * torch.tanh(p[..., K * D:2 * K * D].reshape(*p.shape[:-1], K, D))
        log_sd = p[..., 2 * K * D:3 * K * D].reshape(*p.shape[:-1], K, D).clamp(-7, 4)
        stay = p[..., 3 * K * D:]
        q = self.event(o)
        ev, mu_e, ls_e = q[..., 0], a + v5.OFF * torch.tanh(q[..., 1:1 + D]), q[..., 1 + D:].clamp(-7, 4)
        return (logit, mu, log_sd, stay, ev, mu_e, ls_e), h


def disc(mu, sd, y, r):
    n = torch.distributions.Normal(mu, sd)
    return (n.cdf(y + r / 2) - n.cdf(y - r / 2)).clamp_min(1e-12)


def nll(out, prev, y, m, r):
    logit, mu, log_sd, stay, ev, mu_e, ls_e = out
    y_, r_ = y.unsqueeze(-2), r.unsqueeze(-2)
    wide = disc(torch.zeros_like(y_), torch.full_like(y_, OUT_SD), y_, r_)
    p_move = (torch.softmax(logit, -2) * ((1 - EPS) * disc(mu, log_sd.exp(), y_, r_) + EPS * wide)).sum(-2)
    pi = torch.sigmoid(stay)
    same = ((y - prev).abs() < r / 2).float()
    lp_reg = (torch.log(pi * same + (1 - pi) * p_move + 1e-12) * m).sum(-1)
    lp_evt = (torch.log((1 - EPS) * disc(mu_e, ls_e.exp(), y, r) + EPS * wide.squeeze(-2)) * m).sum(-1)
    return -torch.logaddexp(nn.functional.logsigmoid(-ev) + lp_reg, nn.functional.logsigmoid(ev) + lp_evt)


def sample(out, prev, msk, gen):
    """out의 마지막 시점에서 다음 샷 표본 (배치). msk: 관측 변수."""
    logit, mu, log_sd, stay, ev, mu_e, ls_e = (t[:, -1] for t in out)
    B = prev.shape[0]
    w = torch.softmax(logit, 1).permute(0, 2, 1).reshape(B * D, K)
    k = torch.multinomial(w, 1, generator=gen).reshape(B, D)
    mv = mu.gather(1, k.unsqueeze(1)).squeeze(1) + log_sd.gather(1, k.unsqueeze(1)).squeeze(1).exp() * torch.randn(B, D, device=prev.device, generator=gen)
    keep = torch.rand(B, D, device=prev.device, generator=gen) < torch.sigmoid(stay)
    z = torch.where(keep, prev, mv)
    is_ev = (torch.rand(B, 1, device=prev.device, generator=gen) < torch.sigmoid(ev).unsqueeze(-1))
    z = torch.where(is_ev, mu_e + ls_e.exp() * torch.randn(B, D, device=prev.device, generator=gen), z)
    return (z * msk).clamp(-50, 50)


def dad_loss(model, x, y, m, r, gen):
    """앞 HALF샷 실측 입력 → 뒤 HALF샷 생성 입력. 손실은 실제 다음 값의 NLL (생성 표본은 그래디언트 차단)."""
    out, h = model(x[:, :HALF])
    msk = (x[:, 0, D:2 * D] == 0).float()
    hist = list(x[:, :HALF, :D].unbind(1))
    zp = sample(out, hist[-1], msk, gen).detach()
    tot, cnt = 0.0, 0.0
    for t in range(HALF, x.shape[1]):
        a = torch.stack(hist[-v5.ANCH + 1:] + [zp], 1).median(1).values
        inp = torch.cat([zp, x[:, t, D:2 * D + 2], a], -1).unsqueeze(1)
        out, h = model(inp, h)
        l = nll(tuple(o for o in out), zp.unsqueeze(1), y[:, t:t + 1], m[:, t:t + 1], r[:, t:t + 1])
        tot = tot + (l * (m[:, t].sum(-1, keepdim=True) > 0)).sum(); cnt += m[:, t].sum()
        hist.append(zp)
        zp = sample(out, zp, msk, gen).detach()
    return tot / cnt.clamp_min(1)


@torch.no_grad()
def val_nll(model, seqs, n=150):
    tot = nv = 0.0
    for x, z, m, r in seqs[:n]:
        out, _ = model(torch.tensor(x[None, :-1], device=DEV))
        l = nll(out, torch.tensor(z[None, :-1], device=DEV), torch.tensor(z[None, 1:], device=DEV),
                torch.tensor(m[None, 1:].astype(np.float32), device=DEV), torch.tensor(r[None, 1:], device=DEV))
        tot += l.sum().item(); nv += m[1:].sum()
    return tot / nv


def train(iters=ITERS):
    OUT.mkdir(parents=True, exist_ok=True); (OUT / "ckpt").mkdir(exist_ok=True)
    torch.manual_seed(SEED); rng = np.random.default_rng(SEED)
    gen = torch.Generator(device=DEV); gen.manual_seed(SEED)
    res = v4.stream_res()
    tr, va = v5.load("train", res), v5.load("val", res)
    model = WorldV7()
    v5.OUT = WOUT / "v6"
    base, it6 = v5.best()
    model.base.load_state_dict(base.state_dict())
    model = model.to(DEV)
    print(f"v6 iter {it6}에서 시작. 학습 세션 {len(tr)}, 검증 세션 {len(va)}", flush=True)
    opt = torch.optim.Adam(model.parameters(), 5e-4)
    log, t0, run = [], time.time(), []
    for it in range(1, iters + 1):
        x, y, m, r, prev = (t.to(DEV) for t in v5.batch(tr, rng))
        out, _ = model(x)
        l_tf = (nll(out, prev, y, m, r) * (m.sum(-1) > 0)).sum() / m.sum()
        l_dad = dad_loss(model, x[:DAD_B], y[:DAD_B], m[:DAD_B], r[:DAD_B], gen)
        loss = l_tf + l_dad
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        run.append((l_tf.item(), l_dad.item()))
        if it % EVAL_EVERY == 0:
            model.eval(); v = val_nll(model, va); model.train()
            rr = np.mean(run, 0)
            log.append({"iter": it, "min": round((time.time() - t0) / 60, 1), "train_tf": rr[0], "train_dad": rr[1], "val_nll_var": v}); run = []
            pd.DataFrame(log).to_csv(OUT / "train_log.csv", index=False)
            print(log[-1], flush=True)
            torch.save({"model": model.state_dict(), "it": it}, OUT / "ckpt" / f"iter_{it}.pt")


def best():
    log = pd.read_csv(OUT / "train_log.csv")
    it = int(log.loc[log["val_nll_var"].idxmin(), "iter"])
    m = WorldV7(); m.load_state_dict(torch.load(OUT / "ckpt" / f"iter_{it}.pt", weights_only=False, map_location="cpu")["model"]); m.eval()
    return m, it


@torch.no_grad()
def rollout(model, s, n, rng):
    from src.simulator.streams import HIST
    gen = torch.Generator(); gen.manual_seed(int(rng.integers(1 << 31)))
    z0, m0 = s["z"][:HIST], s["m"][:HIST]
    a0 = v5.anchors(z0, m0)
    st = np.zeros((HIST, 1), np.float32); st[0] = 1
    x = np.concatenate([z0, (~m0).astype(np.float32), s["gap"][:HIST, None], st, a0], 1).astype(np.float32)
    out, h = model(torch.tensor(x[None]))
    msk = torch.tensor(m0[-1:].astype(np.float32))
    gap = float(np.median(s["gap"][1:HIST]))
    Z = [torch.tensor(z) for z in z0]
    zp = sample(out, Z[-1][None], msk, gen)[0]
    for _ in range(n):
        Z.append(zp)
        a = torch.stack(Z[-v5.ANCH:]).median(0).values
        inp = torch.cat([zp, (1 - msk[0]), torch.tensor([gap, 0.0]), a]).float()[None, None]
        out, h = model(inp, h)
        zp = sample(out, zp[None], msk, gen)[0]
    return torch.stack(Z).numpy().astype(np.float32)


if __name__ == "__main__":
    if "train" in sys.argv:
        train()
    if "gate" in sys.argv:
        v4.OUT, v4.best, v4.rollout = OUT, best, rollout
        v4.gate()
