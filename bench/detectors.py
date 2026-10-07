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
  REGISTRY에 이름을 추가한다. 그러면 시험장(bench.wm_lab, bench.wm_recall)에 그대로 들어간다.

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
        self.span = (train["ts"].min(), train["ts"].max())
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
        self.span = (train["ts"].min(), train["ts"].max())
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


class FinalAE(Detector):
    """팀 최종 모델(develop run_final.py)의 경보 모델: src.autoencoder.ShotAE (5개 seed 평균 재구성 오차) + 같은 세션 기준 비율.
    설정은 run_final.ALARM_CONFIG와 같음 — CN7 prev_cycle13·직전 30일, RG3 all24·이전 전체. 경보선 = holdout 비율의 99.5% 분위.
    학습 시점: 시험 틀의 다른 모델과 같게 '제품의 첫 라벨 이전'(배포 모델은 제공 기간 끝까지 학습하지만, 그러면 RG3는 학습 밖 세션이 거의 없음).
    비율: src.autoencoder.adaptive_ratio와 같음 — 현재보다 10샷 앞에서 끝나는 30샷 raw 중앙값 대비, 기준 10샷 미만이면 NaN.
    학습 결과는 outputs/bench/final_ae_<제품>.pt에 캐시."""
    name = "final_ae"
    CONFIG = {"CN7": ("prev_cycle13", 30), "RG3": ("all24", None)}
    prod = None
    deploy = False

    def fit(self, train):
        import torch  # noqa: F401
        from run_autoencoder import INPUTS
        from src.autoencoder import ShotAE, reference_shots, adaptive_ratio as ar
        from src.features import production_stream, recording_resolution
        cache = OUT_DIR / "bench" / f"{self.name}_{self.prod}.pt"
        if self.deploy:                                                 # run_final.py와 같은 흐름·학습 끝 시점
            from run_final import gated_stream
            stream = gated_stream()[0]
            first = stream.loc[stream["src"] != "external", "ts"].max() + pd.Timedelta(seconds=1)
            stream = stream[stream["src"] != "external"]
        else:
            stream = production_stream()
            first = pd.read_parquet(OUT_DIR / "data" / "labeled_shots.parquet").query("product == @self.prod")["ts"].min()
        cols_key, days = self.CONFIG[self.prod]
        ref = reference_shots(stream, self.prod, first, days)
        self.span = (ref["ts"].min(), ref["ts"].max())                  # 학습 구간 (실측 고장 주입 시험에서 공통 학습 밖 세션을 고를 때 사용)
        if cache.exists():
            self.m = ShotAE.load(cache); self.thr = float(self.m.extra["thr_ratio"]); return self
        self.m = ShotAE(ref, INPUTS[cols_key], recording_resolution(ref, INPUTS[cols_key]))
        ps = stream[stream["product"] == self.prod]
        ratio = ar(ps, self.m(ps))
        self.thr = float(np.nanquantile(ratio.loc[self.m.holdout.index].to_numpy(), 0.995))
        cache.parent.mkdir(parents=True, exist_ok=True)
        self.m.save(cache, thr_ratio=self.thr)
        return self

    def score(self, X, session):
        raw = pd.Series(self.m(X[FEATS] if set(FEATS) <= set(X.columns) else X))
        base = raw.groupby(np.asarray(session)).transform(lambda x: x.shift(10).rolling(30, min_periods=10).median())
        return (raw / base).to_numpy()


class FinalAEDeploy(FinalAE):
    """배포 그대로의 최종 AE (run_final.py: 제공 기간 끝까지 학습). 라벨 기간이 학습에 들어가므로 실측 E1·E2에는 쓰지 않고 시험장(합성 하루)에서만 사용."""
    name = "final_deploy"
    deploy = True


class FinalAESim(FinalAE):
    """비교 실험 (2026-10-07, 결과 보기 전 고정): 최종 AE와 같은 구조·입력 열·경보선 규칙이되 **시뮬레이터 정상 샷으로 학습**.
    학습 데이터: 시험장 최종 구성(bench.wm_lab --v5와 같은 앙상블·벤트 이어 가기)으로 만든 가상 20일, 시드 SEED+500 (시험 하루들의 시드 SEED, SEED+1과 겹치지 않음).
      불량 샷, 건조 이상 구간, 설비 급변 사건 샷, 세션 첫 20샷(팀 AE와 같은 예열 제외)을 뺀 샷만. 시간순 70/10/20 분할은 ShotAE와 같음.
    목적: 시뮬레이터 정상값과 실측의 차이(도메인 차이)가 시험장 결론에 영향을 주는지 확인. 실측 E1·E2에는 쓰지 않음."""
    name = "final_sim"
    DAYS, SEED_OFF = 20, 500

    def fit(self, train):
        import torch  # noqa: F401
        from run_autoencoder import INPUTS
        from src.autoencoder import ShotAE
        from src.config import SEED
        from src.features import recording_resolution
        from twin.policy import run_day
        cache = OUT_DIR / "bench" / f"{self.name}_{self.prod}.pt"
        self.span = (pd.Timestamp("1900-01-01"), pd.Timestamp("1900-01-02"))   # 실측 학습 구간 없음
        if cache.exists():
            self.m = ShotAE.load(cache); self.thr = float(self.m.extra["thr_ratio"]); return self
        from bench.sim import ours, z_stats
        from bench.wm_lab import contexts, make_day, world
        from twin.priors import PRIORS
        v9, model = world()
        stats = z_stats(ours())
        H = pd.read_csv(OUT_DIR / "twin" / "v5" / "hm_accepted.csv")
        extra = [c for c in ("pm_interval", "lot_sd", "ep_len_max", "ep_len_min", "moist_len", "k_share") if c in H.columns]
        ens = H[["set"] + list(PRIORS) + extra].to_dict("records")
        ctxs = contexts(self.prod)
        rng = np.random.default_rng(SEED + self.SEED_OFF + (0 if self.prod == "CN7" else 1))
        parts, V = [], None
        for k in range(self.DAYS):
            th = ens[rng.integers(len(ens))]
            if k % 10 == 0 or V is None:
                th_run = th; V, since = rng.uniform(0, th["vent_rate"] * th["pm_interval"]), rng.uniform(0, th["pm_interval"])
            th = th_run
            if since >= th["pm_interval"]:
                V, since = 0.0, 0
            d = make_day(self.prod, th, rng, v9, model, ctxs, stats, V)
            V += th["vent_rate"] * len(d.X); since += len(d.X)
            bad = run_day(d, {})["_defect"].any(1)
            df = pd.DataFrame(d.X, columns=FEATS).assign(session=k * 10000 + d.session, keep=~bad & ~d.moist & ~d.a_event & (d.pos >= 20))
            parts.append(df)
        allx = pd.concat(parts, ignore_index=True)
        ref = allx[allx["keep"]]
        cols_key, _ = self.CONFIG[self.prod]
        self.m = ShotAE(ref, INPUTS[cols_key], recording_resolution(ref, INPUTS[cols_key]))
        ratio = pd.Series(self.score(allx, allx["session"].to_numpy()), index=allx.index)
        self.thr = float(np.nanquantile(ratio.loc[self.m.holdout.index].to_numpy(), 0.995))
        cache.parent.mkdir(parents=True, exist_ok=True)
        self.m.save(cache, thr_ratio=self.thr)
        return self


REGISTRY = {"ae": AE, "iforest": IForest, "speed_rule": SpeedRule, "final_ae": FinalAE, "final_deploy": FinalAEDeploy, "final_sim": FinalAESim}
# 다른 최종 모델 연결 예: REGISTRY["final"] = FinalModel  (Detector 계약을 지키는 클래스)


def load(name: str, prod: str) -> Detector:
    d = REGISTRY[name]()
    d.prod = prod
    return d.fit(train_window(prod))


def shot_stream() -> pd.DataFrame:
    """CN7·RG3 정제 샷 흐름 전체 (비라벨·보간·외삽, 세팅 일치 샷만) + 라벨 불량 유형 + 세션. twin.profile이 사용."""
    from src.cleaning import load_external_rows, load_labeled_rows
    d = OUT_DIR / "data"
    parts = [pd.read_parquet(d / "unlabeled_shots.parquet").assign(period="unlabeled"),
             pd.read_parquet(d / "labeled_shots.parquet").assign(period="interp"),
             pd.read_parquet(d / "external_shots.parquet").assign(period="extrap")]
    s = pd.concat(parts, ignore_index=True).drop_duplicates(["product", "ts"], keep="last")
    s = s[s["setting_ok"]].sort_values(["product", "ts"]).reset_index(drop=True)
    rows = pd.concat([load_labeled_rows(), load_external_rows()])
    reason = rows.query("y == 1").groupby(["product", "ts"])["Reason"].agg(lambda r: "+".join(sorted(set(r))))
    s = s.merge(reason.rename("reason"), on=["product", "ts"], how="left")
    s["session"] = s.groupby("product")["ts"].transform(lambda t: sessions_of(t))
    return s
