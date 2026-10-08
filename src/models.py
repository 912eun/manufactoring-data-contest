"""모델. 하이퍼파라미터는 사전 고정값이며 평가 결과를 보고 바꾸지 않는다.

모든 fit 함수의 형식: fit(X_train, y_train, feats, **kw) → score(X) (클수록 위험)
- 표준화·상수 열 제외는 학습 fold 안에서만 한다 (Prep). 전체 데이터에 먼저 fit하면 정규화 누수.
- score(X)는 샷마다 독립이어야 한다: 같은 샷은 어떤 샷들과 함께 넣어도 같은 점수가 나와야 한다.
  run_eval은 같은 점수 함수를 평가 블록·그날 생산 샷·외삽 전체에 따로 호출하고, 생산 분모 계산에서는
  두 호출의 점수를 이어 붙여 다시 줄 세운다. 그래서 X 안에서의 순위·평균·정규화(rank 평균, 블록 내 z 등)는
  쓰지 않는다. 앙상블이나 점수 보정의 기준(평균·표준편차·분위수)은 항상 학습 fold에서 정한다.
  예: 두 모델 점수를 섞을 때는 각 점수를 학습 fold 점수의 평균·표준편차로 z 변환한 뒤 평균한다.
- 새 모델을 비교하려면 같은 형식의 함수를 만들어 VARIANTS에 추가하고 `python run_eval.py --models 이름`으로
  실행한다. MODELS(기본 실행)에는 넣지 않는다 (이유는 VARIANTS 위 주석).

고정 하이퍼파라미터 (공통 seed=42)
  LightGBM  : n_estimators=300, max_depth=4, num_leaves=15, lr=0.05, min_child_samples=5, reg_lambda=10,
              class_weight=balanced. 트리라 표준화 없이 원본 피처 (보고서 2.2 베이스라인)
  CatBoost  : depth=4, iterations=300, lr=0.05, l2=10, Ordered (보고서 2.2 베이스라인)
  RF        : n_estimators=200, min_samples_leaf=5 (보고서 2.1.1 가이드북 방식 재현)
오토인코더(최종 모델)는 학습 데이터가 분할 파일의 train이 아니라 과거 생산 흐름이라 run_autoencoder.py에서 따로 평가한다.
"""
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

from .config import SEED


class Prep:
    """학습 fold 안에서만 상수 열 제외 + 표준화."""

    def __init__(self, X: pd.DataFrame, feats: list[str]):
        self.cols = [c for c in feats if X[c].std() > 0]
        self.scaler = StandardScaler().fit(X[self.cols])

    def __call__(self, X: pd.DataFrame) -> np.ndarray:
        return self.scaler.transform(X[self.cols])


def fit_lightgbm(X, y, feats, **_):
    m = LGBMClassifier(n_estimators=300, max_depth=4, num_leaves=15, learning_rate=0.05,
                       min_child_samples=5, reg_lambda=10, class_weight="balanced",
                       random_state=SEED, verbosity=-1).fit(X[feats], y)
    return lambda Z: m.predict_proba(Z[feats])[:, 1]


def fit_catboost(X, y, feats, **_):
    m = CatBoostClassifier(depth=4, iterations=300, learning_rate=0.05, l2_leaf_reg=10,
                           boosting_type="Ordered", random_seed=SEED, verbose=False, thread_count=4,
                           allow_writing_files=False)
    m.fit(X[feats], y)
    return lambda Z: m.predict_proba(Z[feats])[:, 1]


def fit_rf(X, y, feats, **_):
    p = Prep(X, feats)
    m = RandomForestClassifier(n_estimators=200, min_samples_leaf=5, random_state=SEED, n_jobs=-1).fit(p(X), y)
    return lambda Z: m.predict_proba(p(Z))[:, 1]


# name: (fit 함수, 지도학습 여부). 지도학습 모델은 학습 쪽 불량이 0인 fold를 판정보류로 건너뛴다.
MODELS = {
    "lightgbm": (fit_lightgbm, True),
    "catboost": (fit_catboost, True),
    "rf": (fit_rf, True),
}

# 실험 모델. `python run_eval.py --models 이름,이름`처럼 골라 실행한다 (MODELS 이름도 섞어 쓸 수 있음).
# MODELS와 따로 두는 이유: 기본 실행 결과(outputs/eval/)는 보고서 표의 출처라 실험 결과와 섞지 않는다.
# 실험 결과는 outputs/eval_variants/<이름>/에 저장된다. 순열 p는 정확 계산이라 모델 구성과 무관하다.
VARIANTS: dict = {}
