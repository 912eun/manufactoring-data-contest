"""라벨+미라벨 그래프 GraphSAGE (평균 집계)와 연결 제거 NN. run_eval_gnn.py에서 쓴다.

고정 설정 (2026-10-04, 결과 보기 전 고정 — 모델링_정리 6.2와 같음)
  그래프   : 24개 공정값을 학습 노드 기준으로 표준화한 뒤 최근접 10개. 같은 제품 안에서만
  노드     : 학습 fold 라벨 샷 + 평가 블록 이전 미라벨 샷(unlabeled_cutoffs.csv의 cutoff까지, embargo 적용)
  평가 샷  : 과거 노드(학습 라벨 + 미라벨)에만 연결. 평가 샷끼리는 연결하지 않음 (샷 직후 판정)
  모델     : SAGE 2층, 은닉 32, Adam(lr=0.01, wd=1e-4), 100 epoch, seed 42, 손실은 학습 라벨 노드에만
  연결 제거 NN: 같은 구조에서 이웃 평균 대신 자기 자신을 넣음 → GNN과의 차이 = 이웃 정보의 효과
미라벨 노드는 라벨 없이 이웃 특징으로만 쓴다 (의사 라벨 없음).
"""
import numpy as np
import pandas as pd
import torch
from sklearn.neighbors import NearestNeighbors

from .config import SEED
from .models import Prep

K_NEIGHBORS, HIDDEN, LR, WD, EPOCHS = 10, 32, 0.01, 1e-4, 100


class _SAGE(torch.nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.l1 = torch.nn.Linear(2 * d, HIDDEN)
        self.l2 = torch.nn.Linear(2 * HIDDEN, HIDDEN)
        self.out = torch.nn.Linear(HIDDEN, 1)

    def layer1(self, x, xn):
        return torch.relu(self.l1(torch.cat([x, xn], 1)))

    def layer2(self, h, hn):
        return self.out(torch.relu(self.l2(torch.cat([h, hn], 1)))).squeeze(1)


def _mean_nb(h: torch.Tensor, nb: np.ndarray) -> torch.Tensor:
    return h[torch.as_tensor(nb)].mean(1)


def make_fit(unl: pd.DataFrame, cutoffs: pd.DataFrame, use_edges: bool):
    """fit(X, y, feats, t0, prod, ...) → score(Z). cutoff은 t0 이전에 시작한 forward_all fold 중 마지막 것."""
    cut = cutoffs.sort_values("t0")

    def fit(X, y, feats, t0=None, prod=None, **_):
        c = cut[(cut["product"] == prod) & (cut["t0"] <= t0)].iloc[-1]["unl_cutoff"]
        u = unl[(unl["product"] == prod) & (unl["ts"] <= c)]
        assert u["ts"].max() < t0 and not u["ts"].isin(X["ts"]).any()
        prep = Prep(X, feats)
        xp = np.vstack([prep(X), prep(u)]).astype(np.float32)  # 과거 노드: 라벨 학습 + 미라벨
        n_lab = len(X)
        nn = NearestNeighbors(n_neighbors=K_NEIGHBORS + 1).fit(xp)
        nb = nn.kneighbors(xp, return_distance=False)[:, 1:]  # 자기 자신 제외
        if not use_edges:
            nb = np.arange(len(xp))[:, None]
        torch.manual_seed(SEED)
        m = _SAGE(xp.shape[1])
        opt = torch.optim.Adam(m.parameters(), lr=LR, weight_decay=WD)
        x = torch.as_tensor(xp)
        yt = torch.as_tensor(np.asarray(y), dtype=torch.float32)
        for _ in range(EPOCHS):
            opt.zero_grad()
            h1 = m.layer1(x, _mean_nb(x, nb))
            logit = m.layer2(h1, _mean_nb(h1, nb))[:n_lab]
            torch.nn.functional.binary_cross_entropy_with_logits(logit, yt).backward()
            opt.step()
        m.eval()
        with torch.no_grad():
            h1_past = m.layer1(x, _mean_nb(x, nb))

        def score(Z):
            z = torch.as_tensor(prep(Z).astype(np.float32))
            nbz = nn.kneighbors(z.numpy(), n_neighbors=K_NEIGHBORS, return_distance=False) if use_edges else None
            with torch.no_grad():
                if use_edges:
                    h1 = m.layer1(z, _mean_nb(x, nbz))
                    return m.layer2(h1, _mean_nb(h1_past, nbz)).numpy()
                h1 = m.layer1(z, z)
                return m.layer2(h1, h1).numpy()
        return score
    return fit
