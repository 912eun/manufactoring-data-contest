"""모델과 기준선. 하이퍼파라미터는 사전 고정값이며 평가 결과를 보고 바꾸지 않는다.

모든 fit 함수의 형식: fit(X_train, y_train, feats, **kw) → score(X) (클수록 위험)
- 표준화·상수 열 제외는 학습 fold 안에서만 한다 (Prep). 전체 데이터에 먼저 fit하면 정규화 누수.
- score(X)는 샷마다 독립이어야 한다: 같은 샷은 어떤 샷들과 함께 넣어도 같은 점수가 나와야 한다.
  run_eval은 같은 점수 함수를 평가 블록·그날 생산 샷·외삽 전체에 따로 호출하고, 생산 분모 계산에서는
  두 호출의 점수를 이어 붙여 다시 줄 세운다. 그래서 X 안에서의 순위·평균·정규화(rank 평균, 블록 내 z 등)는
  쓰지 않는다. 앙상블이나 점수 보정의 기준(평균·표준편차·분위수)은 항상 학습 fold에서 정한다.
  예: 두 모델 점수를 섞을 때는 각 점수를 학습 fold 점수의 평균·표준편차로 z 변환한 뒤 평균한다.
- 새 모델을 비교하려면 같은 형식의 함수를 만들어 MODELS에 추가하면 된다.

고정 하이퍼파라미터 (docs/archive 모델링 정리 6.2와 동일)
  LR        : C=1, 클래스 가중 없음
  RF        : n_estimators=200, min_samples_leaf=5
  IF        : n_estimators=200, 학습 fold의 양품 샷만
  군집      : MiniBatchKMeans K=8, 원핫 + 8개 중심까지의 거리 (K·seed 견고성은 docs/archive/03_evaluation_report_5230행.md 참고, 이전 구성 기준)
  CatBoost  : depth=4, iterations=300, lr=0.05, l2=10, Ordered
  공통      : seed=42
"""
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.cluster import MiniBatchKMeans
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .config import SEED


class Prep:
    """학습 fold 안에서만 상수 열 제외 + 표준화."""

    def __init__(self, X: pd.DataFrame, feats: list[str]):
        self.cols = [c for c in feats if X[c].std() > 0]
        self.scaler = StandardScaler().fit(X[self.cols])

    def __call__(self, X: pd.DataFrame) -> np.ndarray:
        return self.scaler.transform(X[self.cols])


def fit_speed_rule(X, y, feats, **_):
    """사출속도 규칙: 학습 fold 양품 샷 기준 |z|. CN7 주 후보 (복잡한 모델과 성능이 같아 단순한 쪽을 택함)."""
    v = X.loc[y == 0, "Max_Injection_Speed"]
    mu, sd = v.mean(), v.std() or 1.0
    return lambda Z: np.abs((Z["Max_Injection_Speed"].to_numpy() - mu) / sd)


def fit_iforest(X, y, feats, **_):
    p = Prep(X[y == 0], feats)
    m = IsolationForest(n_estimators=200, random_state=SEED).fit(p(X[y == 0]))
    return lambda Z: -m.score_samples(p(Z))


def fit_lr(X, y, feats, **_):
    p = Prep(X, feats)
    m = LogisticRegression(C=1.0, max_iter=5000).fit(p(X), y)
    return lambda Z: m.predict_proba(p(Z))[:, 1]


def fit_cluster_lr(X, y, feats, k: int = 8, seed: int = SEED, **_):
    p = Prep(X, feats)
    km = MiniBatchKMeans(n_clusters=k, random_state=seed, n_init=10).fit(p(X))

    def aug(Z):
        z = p(Z)
        return np.hstack([z, np.eye(k)[km.predict(z)], km.transform(z)])

    m = LogisticRegression(C=1.0, max_iter=5000).fit(aug(X), y)
    return lambda Z: m.predict_proba(aug(Z))[:, 1]


def fit_rf(X, y, feats, **_):
    p = Prep(X, feats)
    m = RandomForestClassifier(n_estimators=200, min_samples_leaf=5, random_state=SEED, n_jobs=-1).fit(p(X), y)
    return lambda Z: m.predict_proba(p(Z))[:, 1]


def fit_catboost(X, y, feats, product=None, **_):
    """product를 주면 두 제품 통합 학습(is_rg3 입력 추가). 점수 함수도 score(Z, z_product)로 부른다."""
    cols = list(feats) + (["is_rg3"] if product is not None else [])
    Xc = X[feats].copy()
    if product is not None:
        Xc["is_rg3"] = (np.asarray(product) == "RG3").astype(int)
    m = CatBoostClassifier(depth=4, iterations=300, learning_rate=0.05, l2_leaf_reg=10,
                           boosting_type="Ordered", random_seed=SEED, verbose=False, thread_count=4,
                           allow_writing_files=False)
    m.fit(Xc[cols], y)

    def score(Z, z_product=None):
        Zc = Z[feats].copy()
        if product is not None:
            Zc["is_rg3"] = (np.asarray(z_product) == "RG3").astype(int)
        return m.predict_proba(Zc[cols])[:, 1]

    return score


# name: (fit 함수, 지도학습 여부). catboost_joint는 run_eval에서 다른 제품의 과거 샷을 학습에 더한다.
MODELS = {
    "speed_rule": (fit_speed_rule, False),
    "iforest": (fit_iforest, False),
    "lr": (fit_lr, True),
    "cluster_lr": (fit_cluster_lr, True),
    "rf": (fit_rf, True),
    "catboost": (fit_catboost, True),
    "catboost_joint": (fit_catboost, True),
}



def with_unlabeled(fit, unl: pd.DataFrame, cutoffs: pd.DataFrame):
    """설계 B (2026-10-04 승인): 정상 기준 = 학습 fold 라벨 양품 + 미라벨 샷(cutoff 시각까지).

    - cutoff는 run_splits.py가 만든 outputs/splits/unlabeled_cutoffs.csv에서만 읽는다 (평가 블록 이전 전체, embargo 적용).
    - 미라벨은 양품(y=0)으로 간주한다. 로트 ERR가 있으므로 근사다.
    - 양품만 쓰는 fit(speed_rule, iforest)에만 쓴다. run_eval.run_folds가 prod, fold를 넘겨준다.
    """
    cut = cutoffs.set_index(["product", "fold"])["unl_cutoff"]

    def fit_u(X, y, feats, prod=None, fold=None, **kw):
        u = unl[(unl["product"] == prod) & (unl["ts"] <= cut.loc[(prod, fold)])]
        assert not u["ts"].isin(X["ts"]).any(), "미라벨에 학습 라벨 샷 중복"
        Xa = pd.concat([X[feats + ["ts"]], u[feats + ["ts"]]], ignore_index=True)  # 행 순서 유지 (iforest 무작위 추출이 순서에 의존)
        ya = np.concatenate([np.asarray(y), np.zeros(len(u), dtype=int)])
        return fit(Xa, ya, feats, prod=prod, fold=fold, **kw)
    return fit_u


def block_eta2(values: pd.DataFrame, ts: pd.Series, gap_min: float) -> pd.Series:
    """열마다 블록 간 분산 비율 η² = 블록 간 제곱합 / 전체 제곱합. 블록 = 샷 간격이 gap_min분을 넘으면 새 블록."""
    order = np.argsort(ts.to_numpy(), kind="mergesort")
    t = ts.to_numpy()[order]
    blk = np.concatenate([[0], np.cumsum(np.diff(t).astype("timedelta64[s]").astype(float) / 60 > gap_min)])
    v = values.iloc[order].reset_index(drop=True).astype(float)
    v["_blk"] = blk
    total = ((v.drop(columns="_blk") - v.drop(columns="_blk").mean()) ** 2).sum()
    g = v.groupby("_blk")
    between = (g.size().to_numpy()[:, None] * (g.mean() - v.drop(columns="_blk").mean()) ** 2).sum()
    return (between / total.replace(0, np.nan)).fillna(1.0)


def with_invariant(fit, threshold: float, gap_min: float, log: list | None = None):
    """시기 불변 변수만 쓰는 변형 (2026-10-04 승인, 결과 보기 전 고정).

    학습 데이터(라벨 양품 + 미라벨, 라벨 정보 미사용)에서 열마다 블록 간 분산 비율 η²를 구해
    threshold 이상인 열(천천히 표류하는 변수)을 뺀다. with_unlabeled 안쪽에 두어 X에 ts가 있어야 한다.
    log가 있으면 fold별 유지 열과, 학습 데이터 점수의 η²(점수의 시기 예측력, 진단 B)를 남긴다.
    """
    def fit_i(X, y, feats, **kw):
        normal = X[np.asarray(y) == 0]
        eta = block_eta2(normal[feats], normal["ts"], gap_min)
        keep = [c for c in feats if eta[c] < threshold]
        if fit is fit_speed_rule and "Max_Injection_Speed" not in keep:
            raise ValueError("speed_rule: 사출속도가 시기 변수로 제외됨")
        score = fit(X, y, keep, **kw)
        if log is not None:
            s = pd.DataFrame({"s": score(normal)})
            log.append({"product": kw.get("prod"), "fold": kw.get("fold"), "keep": keep, "eta": eta.to_dict(),
                        "score_eta2": float(block_eta2(s, normal["ts"], gap_min)["s"])})
        return score
    return fit_i


def with_period_log(fit, gap_min: float, log: list):
    """원래 모델에도 같은 진단 B(학습 데이터 점수의 η²)를 남긴다."""
    def fit_l(X, y, feats, **kw):
        score = fit(X, y, feats, **kw)
        normal = X[np.asarray(y) == 0]
        log.append({"product": kw.get("prod"), "fold": kw.get("fold"), "score_eta2": float(block_eta2(pd.DataFrame({"s": score(normal)}), normal["ts"], gap_min)["s"])})
        return score
    return fit_l
