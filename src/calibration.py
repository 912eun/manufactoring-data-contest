"""점수 → 제조 이상 확률 보정과 확률 품질 지표. 모델과 무관하게 점수 표만 받는다.

입력 표 열: product, ts, period('fit' = 제공 기간, 'test' = 외삽셋), score(클수록 위험), y(0/1), [block]
보정 (2026-10-04 고정)
  - Platt: 로지스틱 회귀 y ~ a·f(score) + b. f = log(score) (양수 점수) 또는 logit(score) (0~1 확률 점수). 주 방법
  - 등위(isotonic): 비교용. 불량이 적어 계단이 과적합될 수 있음
  - 제품별로 따로 학습 (제품마다 점수 척도·불량률이 다름)
지표: Brier, 기준 Brier(학습 불량률을 모든 샷에 예측), Brier 기술점수 = 1 − Brier/기준, 로그 손실, ECE(분위 5구간)
불확실성: 학습 샷을 부트스트랩(500회)해 보정기를 다시 맞추고 샷별 확률의 5~95% 구간
주의: 라벨 구간은 불량이 몰린 구간이라 확률은 '라벨 구간 기준'이다. 생산 기준 확률은 prior_shift()로 사전확률을 바꿔 계산.
"""
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

EPS = 1e-6


def transform(score: np.ndarray, kind: str) -> np.ndarray:
    s = np.asarray(score, float)
    if kind == "prob":
        s = np.clip(s, EPS, 1 - EPS)
        return np.log(s / (1 - s))
    return np.log(np.clip(s, EPS, None))


class Platt:
    def __init__(self, kind: str):
        self.kind = kind

    def fit(self, score, y):
        self.m = LogisticRegression(C=1e4, max_iter=1000).fit(transform(score, self.kind)[:, None], y)
        return self

    def predict(self, score):
        return self.m.predict_proba(transform(score, self.kind)[:, None])[:, 1]


class Isotonic:
    def __init__(self, kind: str):
        self.kind = kind

    def fit(self, score, y):
        self.m = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(transform(score, self.kind), y)
        return self

    def predict(self, score):
        return self.m.predict(transform(score, self.kind))


def ece(p, y, bins=5):
    q = pd.qcut(pd.Series(p).rank(method="first"), bins, labels=False)
    d = pd.DataFrame({"p": p, "y": y, "q": q})
    g = d.groupby("q").agg(p=("p", "mean"), y=("y", "mean"), n=("y", "size"))
    return float((g["n"] * (g["p"] - g["y"]).abs()).sum() / len(d)), g


def quality(p, y, prev_fit):
    p = np.clip(p, EPS, 1 - EPS)
    brier = float(np.mean((p - y) ** 2))
    ref = float(np.mean((prev_fit - y) ** 2))
    return {"brier": brier, "brier_ref": ref, "brier_skill": 1 - brier / ref if ref > 0 else np.nan,
            "logloss": float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))), "ece": ece(p, y)[0],
            "mean_p": float(p.mean()), "rate": float(np.mean(y))}


def prior_shift(p, prior_from: float, prior_to: float):
    """사전확률 변경 (Saerens et al. 2002): 라벨 구간 불량률 → 생산 불량률."""
    a = p * prior_to / prior_from
    b = (1 - p) * (1 - prior_to) / (1 - prior_from)
    return a / (a + b)


def calibrate(df: pd.DataFrame, kind: str, n_boot=500, seed=42):
    """제품별로 fit 기간에서 보정기를 학습하고 test 기간에 적용. 반환: (샷별 확률 표, 지표 표)."""
    rng = np.random.default_rng(seed)
    out, rows = [], []
    for prod, g in df.groupby("product"):
        fit, test = g[g["period"] == "fit"], g[g["period"] == "test"]
        if fit["y"].sum() == 0 or len(test) == 0:
            continue
        prev = fit["y"].mean()
        res = test[["product", "ts", "y", "score"]].copy()
        for name, cls in (("platt", Platt), ("isotonic", Isotonic)):
            cal = cls(kind).fit(fit["score"].to_numpy(), fit["y"].to_numpy())
            res[f"p_{name}"] = cal.predict(test["score"].to_numpy())
            rows.append({"product": prod, "method": name, "fit_shots": len(fit), "fit_bad": int(fit["y"].sum()),
                         "test_shots": len(test), "test_bad": int(test["y"].sum()),
                         **quality(res[f"p_{name}"].to_numpy(), test["y"].to_numpy(), prev)})
        boots = []
        for _ in range(n_boot):
            b = fit.sample(len(fit), replace=True, random_state=int(rng.integers(1 << 31)))
            if b["y"].nunique() < 2:
                continue
            boots.append(Platt(kind).fit(b["score"].to_numpy(), b["y"].to_numpy()).predict(test["score"].to_numpy()))
        B = np.array(boots)
        res["p_platt_lo"], res["p_platt_hi"] = np.percentile(B, 5, 0), np.percentile(B, 95, 0)
        out.append(res)
    return pd.concat(out), pd.DataFrame(rows)
