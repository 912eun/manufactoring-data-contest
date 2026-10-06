"""탐지 모델 플러그인: 시뮬레이터·현장 파이프라인이 모델과 무관하게 쓰는 공통 틀.

계약 (모든 탐지 모델이 지킬 것)
  fit(train)          : train = 그 제품의 '과거 정상' 원값 샷 표 (ts + FEATS, 시간순). 라벨을 쓰지 않는다.
                        임계는 이 표 안에서만 정한다 (기본: 시간순 마지막 20%를 적합에서 빼고 그 점수의 99.5% 분위수).
  score(X, session)   : X = 원값 샷 표(FEATS, 시간순), session = 같은 길이의 세션 번호.
                        반환 = 샷별 점수(클수록 위험). 판정 불가(이력 부족 등)는 NaN.
  thr                 : 경고 임계. score > thr 이면 샷 경고.
  점수는 그 샷과 '같은 세션의 과거 샷'에만 의존해야 한다(미래 샷·호출 묶음 구성에 의존 금지). 시험 틀은 항상 세션 전체를
  시간순으로 넣는다. 팀 원칙(src/models.py: 샷마다 독립)을 지키는 모델은 adaptive=False로 두면 그대로 맞는다.
  세션 적응형 비율(AE·iforest 기본값)은 과거 30샷을 쓰므로 run_eval 틀(블록별 독립 호출)에는 그대로 넣지 않는다.

최종 모델 연결 방법: 아래 Detector를 상속해 _fit_scorer()만 구현하고(또는 fit/score 전체를 구현하고)
  REGISTRY에 이름을 추가한다. 그러면 bench.run의 모든 실험(오경보, 고장 주입 감도, 운영 시뮬레이션)과 대시보드에 그대로 들어간다.

기본 학습 기간 (2026-10-07 고정, run_eval_ae.py와 같음): 제품의 첫 라벨 샷 직전 30일 비라벨 샷
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from src.config import FEATS, OUT_DIR, SEED

TEMPS = [c for c in FEATS if "Temperature" in c]
CYCLE = [c for c in FEATS if c not in TEMPS + ["Clamp_Open_Position", "Average_Screw_RPM"]]
TRAIN_DAYS, VAL_FRAC, Q, WIN, MIN_HIST = 30, 0.2, 0.995, 30, 20


def sessions_of(ts: pd.Series, gap_min: float = 30) -> np.ndarray:
    return (pd.Series(ts).diff().dt.total_seconds() / 60 > gap_min).cumsum().to_numpy()


def adaptive_ratio(score: np.ndarray, session: np.ndarray) -> np.ndarray:
    """점수 ÷ 같은 세션 직전 30샷 점수 중앙값. 직전 20샷 미만이면 NaN (팀원 AE 규칙)."""
    s = pd.Series(score)
    base = s.groupby(np.asarray(session)).transform(lambda x: x.shift(1).rolling(WIN, min_periods=MIN_HIST).median())
    return (s / base).to_numpy()


def train_window(prod: str) -> pd.DataFrame:
    """기본 학습 데이터: 첫 라벨 샷 직전 30일 비라벨 정상 샷."""
    unl = pd.read_parquet(OUT_DIR / "data" / "unlabeled_shots.parquet")
    first = pd.read_parquet(OUT_DIR / "data" / "labeled_shots.parquet").query("product == @prod")["ts"].min()
    tr = unl[(unl["product"] == prod) & unl["setting_ok"] & (unl["ts"] < first) & (unl["ts"] > first - pd.Timedelta(days=TRAIN_DAYS))]
    return tr.sort_values("ts").reset_index(drop=True)


class Detector:
    """샷 점수 → 세션 적응형 비율 → 임계. 하위 클래스는 _fit_scorer(Xfit) → (X → 원점수) 함수만 구현."""
    name = "base"
    cols = CYCLE
    adaptive = True

    def _fit_scorer(self, Z: np.ndarray):
        raise NotImplementedError

    def fit(self, train: pd.DataFrame):
        n = int(len(train) * (1 - VAL_FRAC))
        self.sc = StandardScaler().fit(train[self.cols].iloc[:n].to_numpy(float))
        self.raw = self._fit_scorer(self.sc.transform(train[self.cols].iloc[:n].to_numpy(float)))
        val = train.iloc[n:]
        v = self.score(val[FEATS], sessions_of(val["ts"]))
        self.thr = float(np.nanquantile(v, Q))
        return self

    def score(self, X: pd.DataFrame, session: np.ndarray) -> np.ndarray:
        s = self.raw(self.sc.transform(X[self.cols].to_numpy(float)))
        return adaptive_ratio(s, session) if self.adaptive else s


class AE(Detector):
    """팀원 AE 주 설정 재구현 (run_eval_ae.py). 최종 모델 전까지 임시."""
    name = "ae"

    def _fit_scorer(self, Z):
        m = MLPRegressor(hidden_layer_sizes=(16, 6, 16), activation="relu", solver="adam", max_iter=500, random_state=SEED).fit(Z, Z)
        return lambda X: ((m.predict(X) - X) ** 2).mean(1)


class IForest(Detector):
    name = "iforest"

    def _fit_scorer(self, Z):
        m = IsolationForest(n_estimators=200, random_state=SEED).fit(Z)
        return lambda X: -m.score_samples(X)


class SpeedRule(Detector):
    """사출속도 규칙의 세션 적응형 판: |속도 − 직전 30샷 중앙값| / max(MAD, 해상도). 점수가 0인 샷이 많아 비율 대신 차이 자체."""
    name = "speed_rule"
    cols = ["Max_Injection_Speed"]
    adaptive = False

    def fit(self, train):
        self.res = 0.1
        v = self.score(train[FEATS].iloc[int(len(train) * (1 - VAL_FRAC)):], sessions_of(train["ts"].iloc[int(len(train) * (1 - VAL_FRAC)):]))
        self.thr = float(np.nanquantile(v, Q))
        return self

    def score(self, X, session):
        s = pd.Series(X["Max_Injection_Speed"].to_numpy(float))
        g = s.groupby(np.asarray(session))
        med = g.transform(lambda x: x.shift(1).rolling(WIN, min_periods=MIN_HIST).median())
        mad = g.transform(lambda x: (x - x.shift(1).rolling(WIN, min_periods=MIN_HIST).median()).abs().shift(1)
                          .rolling(WIN, min_periods=MIN_HIST).median() * 1.4826)
        return ((s - med).abs() / np.maximum(mad.fillna(self.res), self.res)).to_numpy()


REGISTRY = {"ae": AE, "iforest": IForest, "speed_rule": SpeedRule}
# 최종 모델 연결 예: REGISTRY["final"] = FinalModel  (Detector 계약을 지키는 클래스)


def load(name: str, prod: str) -> Detector:
    return REGISTRY[name]().fit(train_window(prod))
