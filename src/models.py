"""모델과 기준선. 하이퍼파라미터는 사전 고정값이며 평가 결과를 보고 바꾸지 않는다.

모든 fit 함수의 형식: fit(X_train, y_train, feats, **kw) → score(X) (클수록 위험)
- 표준화·상수 열 제외는 학습 fold 안에서만 한다 (Prep). 전체 데이터에 먼저 fit하면 정규화 누수.
- score(X)는 샷마다 독립이어야 한다: 같은 샷은 어떤 샷들과 함께 넣어도 같은 점수가 나와야 한다.
  run_eval은 같은 점수 함수를 평가 블록·그날 생산 샷·외삽 전체에 따로 호출하고, 생산 분모 계산에서는
  두 호출의 점수를 이어 붙여 다시 줄 세운다. 그래서 X 안에서의 순위·평균·정규화(rank 평균, 블록 내 z 등)는
  쓰지 않는다. 앙상블이나 점수 보정의 기준(평균·표준편차·분위수)은 항상 학습 fold에서 정한다.
  예: 두 모델 점수를 섞을 때는 각 점수를 학습 fold 점수의 평균·표준편차로 z 변환한 뒤 평균한다.
- 새 모델을 비교하려면 같은 형식의 함수를 만들어 VARIANTS에 추가하고 `python run_eval.py --models 이름`으로
  실행한다. MODELS(기본 실행)에는 넣지 않는다 (이유는 VARIANTS 위 주석).

고정 하이퍼파라미터 (docs/archive 모델링 정리 6.2와 동일)
  LR        : C=1, 클래스 가중 없음
  RF        : n_estimators=200, min_samples_leaf=5
  IF        : n_estimators=200, 학습 fold의 양품 샷만
  군집      : MiniBatchKMeans K=8, 원핫 + 8개 중심까지의 거리 (K·seed 견고성은 docs/archive/03_evaluation_report_5230행.md 참고, 이전 구성 기준)
  CatBoost  : depth=4, iterations=300, lr=0.05, l2=10, Ordered
  공통      : seed=42
변형 (VARIANTS, 보고서 2장)
  LightGBM  : n_estimators=300, max_depth=4, num_leaves=15, lr=0.05, min_child_samples=5, reg_lambda=10,
              class_weight=balanced. 트리라 표준화 없이 원본 피처
  LGBM+IF   : 0.5·z(logit LightGBM) + 0.5·z(IF). z 기준은 LightGBM은 학습 fold 전체, IF는 학습 fold 양품.
              학습 불량 0건이면 IF 단독
"""
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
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


def _iforest(X, y, feats):
    """학습 fold 양품 샷만으로 IF 학습. (점수 함수, 양품 샷) 반환."""
    good = X[y == 0]
    p = Prep(good, feats)
    m = IsolationForest(n_estimators=200, random_state=SEED).fit(p(good))
    return (lambda Z: -m.score_samples(p(Z))), good


def fit_iforest(X, y, feats, **_):
    return _iforest(X, y, feats)[0]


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


def fit_iforest_all(X, y, feats, **_):
    """학습 fold의 양품+불량 전체로 IF 학습 (라벨은 쓰지 않고 불량을 빼지도 않음).
    fit_iforest(양품만)와 비교하려고 만든 변형. 보고서에는 쓰지 않았다."""
    p = Prep(X, feats)
    m = IsolationForest(n_estimators=200, random_state=SEED).fit(p(X))
    return lambda Z: -m.score_samples(p(Z))


def _lgbm(X, y, feats):
    m = LGBMClassifier(n_estimators=300, max_depth=4, num_leaves=15, learning_rate=0.05,
                       min_child_samples=5, reg_lambda=10, class_weight="balanced",
                       random_state=SEED, verbosity=-1)
    return m.fit(X[feats], y)


def fit_lightgbm(X, y, feats, **_):
    m = _lgbm(X, y, feats)
    return lambda Z: m.predict_proba(Z[feats])[:, 1]


def _zfit(train_scores):
    """학습 fold 점수의 평균·표준편차로 z 변환 함수를 만든다 (호출 집합과 무관하게 같은 샷 = 같은 값)."""
    mu, sd = float(np.mean(train_scores)), float(np.std(train_scores)) or 1.0
    return lambda s: (np.asarray(s, float) - mu) / sd


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fit_lgbm_iforest(X, y, feats, **_):
    """0.5·z(logit LightGBM) + 0.5·z(IF). 학습 불량 0건이면 LightGBM을 학습할 수 없어 IF 단독.
    그래서 supervised=False로 등록한다 (run_eval이 건너뛰지 않게). 대체 여부는 fold_metrics의 train_bad로 확인."""
    if_score, good = _iforest(X, y, feats)
    z_if = _zfit(if_score(good))
    if np.sum(y) == 0:
        return lambda Z: z_if(if_score(Z))
    m = _lgbm(X, y, feats)
    lg_score = lambda Z: _logit(m.predict_proba(Z[feats])[:, 1])
    z_lg = _zfit(lg_score(X))
    return lambda Z: 0.5 * z_lg(lg_score(Z)) + 0.5 * z_if(if_score(Z))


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


# 실험 모델. `python run_eval.py --models lightgbm,lgbm_iforest`처럼 이름을 골라 실행한다 (MODELS 이름도 섞어 쓸 수 있음).
# MODELS와 따로 두는 이유: summarize의 순열 검정은 난수 하나를 (제품, 분할, 모델) 순서로 이어 쓰므로,
# 기본 실행에 모델을 추가하면 다른 모델들의 p값이 바뀔 수 있다.
VARIANTS = {
    "lightgbm": (fit_lightgbm, True),
    "lgbm_iforest": (fit_lgbm_iforest, False),
    "iforest_all": (fit_iforest_all, False),
}


# ---------------------------------------------------------------- 모델 조합 (2026-10-07, 결과 보기 전 고정)
"""조합 실험: IF · CatBoost · 팀 최종 AE(순위 설정 raw) · LSTM-AE를 단일·z평균 조합으로 비교한다.

성분 (비지도 성분의 학습·점수는 src/seq_models.py 설명)
  if   : fit_iforest (학습 fold 양품)                         변환 없음,  z 기준 = 학습 fold 양품
  cat  : fit_catboost (학습 fold 전체, 지도)                   logit,      z 기준 = 학습 fold 전체
  ae   : src.seq_models ae_final (t0 이전 생산 흐름 전체 기준)   log,        z 기준 = 학습 fold 양품
  lstm : src.seq_models lstm_ae (같은 세션 직전 10샷 창)        log,        z 기준 = 학습 fold 양품
조합 점수 = 성분 z의 단순 평균 (가중치 같음). 학습 fold 불량 0건이면 cat을 빼고 나머지 비지도 성분만 평균
  (그래서 조합은 supervised=False로 등록. 대체 여부는 fold_metrics의 train_bad로 확인)

후보 (9개 신규 + 기존 iforest·catboost = 11개)
| 이름          | 성분              |
|---------------|-------------------|
| ae_final      | ae                |
| lstm_ae       | lstm              |
| c_if_cat      | if + cat          |
| c_ae_if       | ae + if           |
| c_ae_cat      | ae + cat          |
| c_lstm_cat    | lstm + cat        |
| c_ae_lstm     | ae + lstm         |
| c_ae_if_cat   | ae + if + cat     |
| c_all         | ae + lstm + if + cat |
실행: python -m src.seq_models (캐시) → python run_eval.py --models iforest,catboost,ae_final,lstm_ae,c_if_cat,c_ae_if,c_ae_cat,c_lstm_cat,c_ae_lstm,c_ae_if_cat,c_all
"""


def _seq_component(col):
    def fit(X, y, feats, t0=None, prod=None, **_):
        from . import seq_models as S
        prod = prod or X["product"].iloc[0]
        t0 = t0 if t0 is not None else S.external_start(prod)   # run_external은 t0를 넘기지 않음 → 외삽 시작
        return lambda Z: np.log(np.maximum(S.lookup(Z, prod, t0, col), 1e-9))
    return fit


def _component(name, X, y, feats, **kw):
    """(점수 함수, z 기준 점수)를 돌려준다."""
    y = np.asarray(y)
    good = X[y == 0]
    if name == "if":
        f, good = _iforest(X, y, feats)
        return f, f(good)
    if name == "cat":
        m = fit_catboost(X, y, feats)
        f = lambda Z: _logit(m(Z))
        return f, f(X)
    f = _seq_component({"ae": "ae_final", "lstm": "lstm_ae"}[name])(X, y, feats, **kw)
    return f, f(good)


def make_combo(parts):
    def fit(X, y, feats, **kw):
        use = [p for p in parts if not (p == "cat" and np.sum(y) == 0)]
        comps = []
        for p in use:
            f, ref = _component(p, X, y, feats, **kw)
            comps.append((f, _zfit(ref)))
        return lambda Z: np.mean([z(f(Z)) for f, z in comps], axis=0)
    return fit


VARIANTS.update({
    "ae_final": (_seq_component("ae_final"), False),
    "lstm_ae": (_seq_component("lstm_ae"), False),
    "c_if_cat": (make_combo(["if", "cat"]), False),
    "c_ae_if": (make_combo(["ae", "if"]), False),
    "c_ae_cat": (make_combo(["ae", "cat"]), False),
    "c_lstm_cat": (make_combo(["lstm", "cat"]), False),
    "c_ae_lstm": (make_combo(["ae", "lstm"]), False),
    "c_ae_if_cat": (make_combo(["ae", "if", "cat"]), False),
    "c_all": (make_combo(["ae", "lstm", "if", "cat"]), False),
})
