"""초기 월드 모델(world.model) 도우미: 사이클 변수 목록, 검증 NLL 최소 체크포인트, 변수별 급변 임계.
사용처: world.factors2(급변 임계), bench.sim·world.jumps2(사이클 변수 CYC)
"""
import numpy as np
import pandas as pd
import torch

from src.config import FEATS
from .model import OUT, WorldModel, load_sessions, mixture_nll

CYC = [i for i, c in enumerate(FEATS) if "Temperature" not in c and c not in ("Clamp_Open_Position",)]


def best_model() -> WorldModel:
    log = pd.read_csv(OUT / "train_log.csv")
    log = log[log["iter"].isin([int(f.stem.split("_")[1]) for f in (OUT / "ckpt").glob("iter_*.pt")])]
    it = int(log.loc[log["val_nll_var"].idxmin(), "iter"])
    s = torch.load(OUT / "ckpt" / f"iter_{it}.pt", weights_only=False, map_location="cpu")
    m = WorldModel(); m.load_state_dict(s["model"]); m.eval()
    print(f"모델: ckpt iter {it} (검증 평균 NLL {log['val_nll_var'].min():.3f})")
    return m


@torch.no_grad()
def posterior(model, x, z, msk):
    """실제 시퀀스에 대한 샷별 [놀람(NLL/관측 변수 수), 성분 사후확률 K]. 첫 샷은 NaN."""
    logit, mu, ls, _ = model(torch.tensor(x[None, :-1]))
    y, m = torch.tensor(z[None, 1:]), torch.tensor(msk[None, 1:].astype(np.float32))
    nll = mixture_nll(logit, mu, ls, y, m)[0].numpy() / np.maximum(msk[1:].sum(1), 1)
    lp = (-0.5 * ((y.unsqueeze(-2) - mu) / ls.exp()) ** 2 - ls) * m.unsqueeze(-2)
    post = torch.softmax(torch.log_softmax(logit, -1) + lp.sum(-1), -1)[0].numpy()
    return np.r_[np.nan, nll], np.vstack([np.full(post.shape[1], np.nan), post])


def calib(model):
    """실제 검증 데이터로 변수별 임계 (v2): |z|와 |Δz|의 99.9% 분위수 (±50 잘림 값 제외)."""
    va = load_sessions("val")
    Zs, Ds, P = [], [], []
    for x, z, m in va:
        _, post = posterior(model, x, z, m)
        P.append(post[1:])
        zz = np.where(m, np.abs(z), np.nan)
        dd = np.where(m[1:] & m[:-1], np.abs(np.diff(z, axis=0)), np.nan)
        Zs.append(zz); Ds.append(dd)
    Z, Dd = np.vstack(Zs), np.vstack(Ds)
    Z[Z >= 50] = np.nan
    Dd[Dd >= 50] = np.nan
    return np.nanquantile(Z, 0.999, axis=0), np.nanquantile(Dd, 0.999, axis=0), np.vstack(P).mean(0)
