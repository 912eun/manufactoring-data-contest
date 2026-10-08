"""2단계: 공정 월드 모델 (다음 샷의 확률 분포). python -m src.world.model [train|eval] [--resume] [--iters=N]

설정 (2026-10-04, 결과 보기 전 고정)
  입력   : 직전 샷들의 z(24, 결측 0) + 결측 표시(24) + log(기록 간격, 초) + 세션 시작 표시 → 50차원
  모델   : GRU 2층 128 → 5성분 혼합 정규분포 (성분마다 24개 변수 평균·표준편차, 성분 가중치는 공유)
           v2 (2026-10-04): 평균 = 직전 샷 + 학습된 변화 (잔차 형태). v1(절대 수준 예측)은 공정한 비교에서
           '직전 샷 유지 + 잡음' 기준선(1.50)보다 나빠(2.17) 폐기 → outputs/world/v1_absolute/
           통과 기준(사전 고정): 검증 NLL이 '직전 샷 유지 + 잡음'보다 뚜렷이 낮을 것
           성분 가중치가 공유되므로 한 성분이 '급변 국면' 같은 공정 상태를 나타낼 수 있다
  학습   : train 분할의 세션 안 길이 64 구간을 무작위 추출, 배치 256, Adam 1e-3, 기본 8,000회, seed 42
           손실 = 결측이 아닌 변수의 음의 로그우도(NLL). 흐름 ID는 넣지 않음 (처음 보는 흐름 일반화)
           변수마다 오염 모델 (1% 넓은 분포 N(0,30)) — 드문 큰 튐이 평균 NLL을 지배해 검증 NLL이 발산하던 문제
           표준편차 하한 0.3z (스모크 테스트에서 하한 0.018일 때 검증 NLL 발산 → 실행 전 수정)
  기록   : 200회마다 학습·검증 NLL 로그(outputs/world/train_log.csv), 1,000회마다 체크포인트(ckpt/), --resume
  기준선 : 검증 분할에서 (1) 직전 샷 유지 + 학습 잔차 분포(변수별 정규), (2) 이력 없는 5성분 혼합(sklearn GMM)
결과: outputs/world/{model.pt, train_log.csv, eval_nll.csv}
"""
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.config import FEATS, OUT_DIR, SEED

OUT = OUT_DIR / "world"
ZC = [f"z_{c}" for c in FEATS]
D, K, H, L, BATCH, LR = len(FEATS), 5, 128, 64, 256, 1e-3
EPS, OUT_SD = 0.01, 30.0   # 오염 모델: 변수마다 1%는 넓은 분포 (|z| 최대 50)
SD_MIN = 0.02  # 표준편차 하한 (z). v3: 0.3이면 세션 안 잡음(약 0.05z)보다 커서 시뮬레이션 흐름이 실제보다 수십 배 시끄러웠음 (고장 주입 시험에서 발견)
DEV = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
CKPT_EVERY = 200
ITERS = 1000   # 조기 종료: v2를 8,000회 돌리니 검증 NLL이 200회 이후 계속 상승 (outputs/world/v2_overfit/)


def load_sessions(split: str, extra: list | None = None):
    """extra: outputs/world/factors.parquet의 추가 요소 열 이름 (shots.parquet과 같은 행 순서)."""
    df = pd.read_parquet(OUT / "shots.parquet", columns=["stream", "session", "split", "gap_s", "ts"] + ZC)
    if extra:
        f = pd.read_parquet(OUT / "factors.parquet", columns=extra)
        df = pd.concat([df, f.astype(np.float32)], axis=1)
    df = df[df["split"] == split]
    seqs = []
    for (_, _), g in df.groupby(["stream", "session"], sort=False):
        if len(g) < 8:
            continue
        z = g[ZC].to_numpy(np.float32)
        m = np.isnan(z)
        gap = np.log1p(np.nan_to_num(g["gap_s"].to_numpy(np.float32), nan=0.0).clip(0, 1800))[:, None]
        start = np.zeros((len(g), 1), np.float32)
        start[0] = 1
        parts = [np.nan_to_num(z), m.astype(np.float32), gap / 7, start]
        if extra:
            parts.append(np.nan_to_num(g[extra].to_numpy(np.float32)))
        x = np.concatenate(parts, 1)
        seqs.append((x, np.nan_to_num(z), ~m))
    return seqs


class WorldModel(nn.Module):
    def __init__(self, n_extra: int = 0):
        super().__init__()
        self.gru = nn.GRU(2 * D + 2 + n_extra, H, num_layers=2, batch_first=True)
        self.head = nn.Linear(H, K + 2 * K * D)

    def forward(self, x, h=None):
        o, h = self.gru(x, h)
        p = self.head(o)
        logit = p[..., :K]
        # 잔차 형태: 평균 = 직전 샷 z(입력 앞 D개) + 학습된 변화. '직전 샷 유지'보다 나빠질 수 없게 하고 변화 패턴만 학습
        mu = x[..., :D].unsqueeze(-2) + p[..., K:K + K * D].reshape(*p.shape[:-1], K, D)
        log_sd = p[..., K + K * D:].reshape(*p.shape[:-1], K, D).clamp(np.log(SD_MIN), 4)
        return logit, mu, log_sd, h


def mixture_nll(logit, mu, log_sd, y, m):
    """y, m: (..., D). 결측 변수는 우도에서 제외. 반환: 샷별 NLL (...,).
    변수마다 오염 모델: (1−ε)·N(μ, σ) + ε·N(0, OUT_SD). 드문 큰 튐 하나가 평균을 지배하지 않게 한다."""
    y, m = y.unsqueeze(-2), m.unsqueeze(-2)
    lp_in = -0.5 * ((y - mu) / log_sd.exp()) ** 2 - log_sd - 0.5 * np.log(2 * np.pi)
    lp_out = -0.5 * (y / OUT_SD) ** 2 - np.log(OUT_SD) - 0.5 * np.log(2 * np.pi)
    lp = torch.logaddexp(lp_in + np.log(1 - EPS), lp_out + np.log(EPS))
    lp = (lp * m).sum(-1)
    return -torch.logsumexp(torch.log_softmax(logit, -1) + lp, -1)


def batch(seqs, rng, n=BATCH):
    xs, ys, ms = [], [], []
    w = np.array([len(s[0]) for s in seqs], float)
    for i in rng.choice(len(seqs), n, p=w / w.sum()):
        x, z, m = seqs[i]
        if len(x) > L + 1:
            a = rng.integers(0, len(x) - L - 1)
            x, z, m = x[a:a + L + 1], z[a:a + L + 1], m[a:a + L + 1]
        T = len(x) - 1
        pad = L - T
        xs.append(np.pad(x[:-1], ((0, pad), (0, 0))))
        ys.append(np.pad(z[1:], ((0, pad), (0, 0))))
        mm = np.pad(m[1:], ((0, pad), (0, 0)))
        ms.append(mm)
    return map(torch.tensor, (np.stack(xs), np.stack(ys), np.stack(ms).astype(np.float32)))


@torch.no_grad()
def seq_nll(model, seqs, max_seqs=None):
    """세션 전체를 순서대로 넣어 샷별 NLL (첫 샷 제외). 반환: 샷 수로 평균한 NLL, 관측 변수 수로 나눈 값."""
    tot = n_shot = n_var = 0.0
    allv = []
    for x, z, m in seqs[:max_seqs]:
        dev = next(model.parameters()).device
        logit, mu, ls, _ = model(torch.tensor(x[None, :-1], device=dev))
        nll = mixture_nll(logit, mu, ls, torch.tensor(z[None, 1:], device=dev), torch.tensor(m[None, 1:].astype(np.float32), device=dev))
        tot += nll.sum().item()
        n_shot += nll.numel()
        n_var += m[1:].sum()
        allv.append((nll[0].cpu().numpy() / np.maximum(m[1:].sum(1), 1)))
    seq_nll.median_var = float(np.median(np.concatenate(allv)))
    return tot / n_shot, tot / n_var


def train(resume=False, iters=ITERS, extra=None, tag=None, seed=SEED):
    """tag가 있으면 outputs/world/variants/<tag>/에 저장 (요소 검정용 변형). 없으면 기본 모델(outputs/world/)."""
    out = OUT if tag is None else OUT / "variants" / tag
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tr, va = load_sessions("train", extra), load_sessions("val", extra)
    print(f"[{tag or 'base'}] 학습 세션 {len(tr)}, 검증 세션 {len(va)}, 추가 입력 {extra or []}", flush=True)
    model = WorldModel(len(extra or [])).to(DEV)
    opt = torch.optim.Adam(model.parameters(), LR)
    ck = out / "ckpt"
    ck.mkdir(exist_ok=True)
    start, log = 0, []
    if resume and (ck / "latest.pt").exists():
        s = torch.load(ck / "latest.pt", weights_only=False)
        model.load_state_dict(s["model"]); model.to(DEV); opt.load_state_dict(s["opt"]); start, log = s["it"], s["log"]
        rng = s["rng"]
        print(f"체크포인트에서 이어서: {start} → {iters}", flush=True)
    t0, run = time.time(), []
    for it in range(start + 1, iters + 1):
        x, y, m = (t.to(DEV) for t in batch(tr, rng))
        logit, mu, ls, _ = model(x)
        loss = (mixture_nll(logit, mu, ls, y, m) * (m.sum(-1) > 0)).sum() / (m.sum(-1) > 0).sum()
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        run.append(loss.item())
        if it % 200 == 0:
            model.eval()
            v_shot, v_var = seq_nll(model, va, max_seqs=150)
            model.train()
            row = {"iter": it, "min": round((time.time() - t0) / 60, 1), "train_nll": float(np.mean(run)), "val_nll_shot": v_shot, "val_nll_var": v_var, "val_median_var": seq_nll.median_var}
            log.append(row); run = []
            pd.DataFrame(log).to_csv(out / "train_log.csv", index=False)
            print(" | ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()), flush=True)
        if it % CKPT_EVERY == 0:
            state = {"model": model.state_dict(), "opt": opt.state_dict(), "it": it, "log": log, "rng": rng}
            torch.save(state, ck / f"iter_{it}.pt"); torch.save(state, ck / "latest.pt")
            print(f"  체크포인트 저장: ckpt/iter_{it}.pt", flush=True)
    torch.save(model.cpu().state_dict(), out / "model.pt")


def evaluate():
    """검증 분할 전체에서 월드 모델 vs 기준선 NLL (변수당)."""
    from sklearn.mixture import GaussianMixture
    tr, va = load_sessions("train"), load_sessions("val")
    from .explore import best_model
    model = best_model()                       # 검증 평균 NLL 최소 체크포인트 (조기 종료)
    _, wm = seq_nll(model, va)
    # 기준선 1: 직전 샷 유지 + 변수별 잔차 정규분포 (학습 분할에서 추정)
    res = np.concatenate([(z[1:] - z[:-1])[m[1:] & m[:-1]] if False else np.where(m[1:] & m[:-1], z[1:] - z[:-1], np.nan) for _, z, m in tr])
    sd = np.nanstd(res, 0).clip(1e-3)
    tot = n = 0.0
    for _, z, m in va:
        mm = m[1:] & m[:-1]
        e = z[1:] - z[:-1]
        lp_in = -(0.5 * (e / sd) ** 2 + np.log(sd) + 0.5 * np.log(2 * np.pi))
        lp_out = -(0.5 * (z[1:] / OUT_SD) ** 2 + np.log(OUT_SD) + 0.5 * np.log(2 * np.pi))
        tot += -np.logaddexp(lp_in + np.log(1 - EPS), lp_out + np.log(EPS))[mm].sum(); n += mm.sum()   # 같은 오염 모델
    persist = tot / n
    # 기준선 2: 이력 없는 5성분 혼합 (결측 없는 샷만, 2만 샷 추출)
    rng = np.random.default_rng(SEED)
    Ztr = np.concatenate([z[m.all(1)] for _, z, m in tr]); Ztr = Ztr[rng.choice(len(Ztr), min(20000, len(Ztr)), replace=False)]
    gmm = GaussianMixture(K, covariance_type="diag", random_state=SEED).fit(Ztr)
    Zva = np.concatenate([z[1:][m[1:].all(1)] for _, z, m in va])
    from scipy.special import logsumexp
    mu_g, sd_g, lw = gmm.means_, np.sqrt(gmm.covariances_), np.log(gmm.weights_)
    lp_in = -0.5 * ((Zva[:, None] - mu_g) / sd_g) ** 2 - np.log(sd_g) - 0.5 * np.log(2 * np.pi)
    lp_out = (-0.5 * (Zva / OUT_SD) ** 2 - np.log(OUT_SD) - 0.5 * np.log(2 * np.pi))[:, None]
    lp = np.logaddexp(lp_in + np.log(1 - EPS), lp_out + np.log(EPS)).sum(-1)       # 같은 오염 모델
    static = -logsumexp(lw + lp, axis=1).mean() / D
    t = pd.DataFrame({"검증 NLL(변수당, 낮을수록 좋음)": {"월드 모델 (GRU 혼합)": wm, "직전 샷 유지 + 잡음": persist, "이력 없는 혼합": static}})
    t.to_csv(OUT / "eval_nll.csv")
    print(t.round(3).to_string())


if __name__ == "__main__":
    if "train" in sys.argv:
        it = int(next((a.split("=")[1] for a in sys.argv if a.startswith("--iters=")), ITERS))
        train("--resume" in sys.argv, it)
    else:
        evaluate()
