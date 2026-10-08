"""샷 단위 오토인코더 (PyTorch, CPU). 라벨을 쓰지 않는 과거 기준 이상탐지 모델.

이전 작업(참고_이전작업/07_오토인코더_보조모델/torch/t01_shot_ae.py)을 레포 구조로 옮긴 것.
학습 데이터 = 평가 시작 이전 생산 흐름(production_stream)의 샷. 라벨 열은 읽지 않는다.

고정 하이퍼파라미터 (이전 작업과 같음. 평가 결과를 보고 바꾸지 않는다)
  구조    : d → 16 → 6 → 16 → d, tanh, 재구성 오차 MSE
  학습    : Adam(lr 1e-3, weight_decay 1e-4), batch 64, 최대 500 epoch, 조기종료 patience 20
  기준 샷 : 평가 시작 t0 이전 D일(30/60/전체)의 같은 품목 샷, 세션 첫 STARTUP_SHOTS샷(예열) 제외
            시간순 70% 학습 / 10% 조기종료 / 20% 경보선(holdout)
  표준화  : 학습분 평균·표준편차, 표준편차 하한 = 기록 최소 단위 (기준 기간에 상수인 열도 변화를 감지)
  점수    : seed 5개 모델의 재구성 오차 평균 (raw)
  적응형  : 같은 세션에서 현재보다 BASE_GAP샷 앞에서 끝나는 BASE_WINDOW샷의 raw 중앙값 대비 비율.
            기준 샷이 MIN_BASE개 미만(세션 시작 약 20샷)이면 판정보류(NaN)
  경보선  : holdout 점수(raw / 적응형 비율)의 ALARM_Q 분위. 오탐률 보고용이며 순위 평가에는 쓰지 않는다
"""
import numpy as np
import pandas as pd
import torch
from torch import nn

from .config import BLOCK_GAP_MIN, FEATS, OUT_DIR, STARTUP_SHOTS

SEEDS = (0, 1, 2, 3, 4)
HIDDEN, LATENT = 16, 6
LR, WEIGHT_DECAY, BATCH, MAX_EPOCHS, PATIENCE = 1e-3, 1e-4, 64, 500, 20
TRAIN_END, ES_END = 0.7, 0.8
BASE_WINDOW, BASE_GAP, MIN_BASE = 30, 10, 10
ALARM_Q = 0.995
ALARM_N, ALARM_K = 10, 3     # 공정 경보: 같은 세션 최근 N샷 중 K샷 이상 경보선 초과

torch.set_num_threads(1)   # 작은 망이라 학습 하나는 스레드 1개, 여러 학습을 프로세스로 병렬 실행


def production_stream(out_dir=None) -> pd.DataFrame:
    """정제된 비라벨·보간·외삽 샷을 합친 생산 흐름. 라벨 열은 넣지 않는다 (비지도 기준·가동 위치 계산용).

    보간 라벨 샷은 비라벨 파일에서 중복으로 빠져 있으므로 합쳐야 실제 생산 순서가 복원된다.
    세션 = 같은 품목에서 샷 간격이 BLOCK_GAP_MIN분을 넘으면 새로 시작. pos_in_session = 세션 안 순서(0부터).
    주의: 라벨 블록 시작은 생산 세션 시작이 아니다 (예: CN7 10/16 라벨 블록은 세션 65번째 샷부터).
    """
    d = (out_dir or OUT_DIR) / "data"
    parts = [pd.read_parquet(d / f"{k}_shots.parquet")[["product", "ts"] + FEATS].assign(src=k)
             for k in ("unlabeled", "labeled", "external")]
    s = pd.concat(parts, ignore_index=True).sort_values(["product", "ts"], kind="mergesort")
    assert not s.duplicated(["product", "ts"]).any(), "생산 흐름에 같은 샷이 두 번 있음"
    gap = s.groupby("product")["ts"].diff().dt.total_seconds().div(60)
    s["session"] = (gap.isna() | (gap > BLOCK_GAP_MIN)).groupby(s["product"]).cumsum().astype(int)
    s["pos_in_session"] = s.groupby(["product", "session"]).cumcount()
    return s.reset_index(drop=True)


def recording_resolution(df: pd.DataFrame, cols: list[str] = FEATS, decimals: int = 3) -> dict:
    """변수별 기록 최소 단위 = 서로 다른 값 사이의 가장 작은 간격 (부동소수 오차는 decimals로 정리).
    표준편차 하한으로 쓴다: 기준 기간에 거의 일정한 변수의 미세한 변화가 지나치게 큰 점수가 되지 않게 한다."""
    res = {}
    for c in cols:
        u = np.unique(np.round(df[c].to_numpy(float), decimals))
        d = np.diff(u)
        res[c] = float(d[d > 0].min()) if (d > 0).any() else 1.0
    return res


def reference_shots(stream: pd.DataFrame, product: str, t0: pd.Timestamp, days: int | None) -> pd.DataFrame:
    """t0 이전 같은 품목의 생산 샷 중 직전 days일(None = 전체 과거), 세션 첫 STARTUP_SHOTS샷(예열) 제외."""
    m = (stream["product"] == product) & (stream["ts"] < t0) & (stream["pos_in_session"] >= STARTUP_SHOTS)
    if days is not None:
        m &= stream["ts"] >= t0 - pd.Timedelta(days=days)
    return stream[m].sort_values("ts")


class _AE(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d, HIDDEN), nn.Tanh(), nn.Linear(HIDDEN, LATENT), nn.Tanh())
        self.dec = nn.Sequential(nn.Linear(LATENT, HIDDEN), nn.Tanh(), nn.Linear(HIDDEN, d))

    def forward(self, x):
        return self.dec(self.enc(x))


def _train(xt: np.ndarray, xe: np.ndarray, seed: int) -> tuple[_AE, int]:
    torch.manual_seed(seed)
    m = _AE(xt.shape[1])
    opt = torch.optim.Adam(m.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    xt, xe = torch.tensor(xt), torch.tensor(xe)
    g = torch.Generator().manual_seed(seed)
    best, best_state, wait, ep = np.inf, None, 0, 0
    for ep in range(MAX_EPOCHS):
        m.train()
        for idx in torch.randperm(len(xt), generator=g).split(BATCH):
            opt.zero_grad()
            ((m(xt[idx]) - xt[idx]) ** 2).mean().backward()
            opt.step()
        m.eval()
        with torch.no_grad():
            el = ((m(xe) - xe) ** 2).mean().item()
        if el < best - 1e-6:
            best, best_state, wait = el, {k: v.clone() for k, v in m.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    m.load_state_dict(best_state)
    return m, ep + 1


class ShotAE:
    """fit: ShotAE(ref, cols, resolution). 점수: model(Z) → raw 재구성 오차 (클수록 평소와 다름)."""

    def __init__(self, ref: pd.DataFrame, cols: list[str], resolution: dict):
        n = len(ref)
        tr, es = ref.iloc[: int(n * TRAIN_END)], ref.iloc[int(n * TRAIN_END): int(n * ES_END)]
        self.holdout = ref.iloc[int(n * ES_END):]
        self.cols = list(cols)
        self.mu = tr[self.cols].mean()
        self.sd = np.maximum(tr[self.cols].std().fillna(0), pd.Series(resolution)[self.cols])
        fits = [_train(self._x(tr), self._x(es), s) for s in SEEDS]
        self.models = [m for m, _ in fits]
        self.epochs = [e for _, e in fits]
        self.threshold = float(np.quantile(self(self.holdout), ALARM_Q))

    def _x(self, Z: pd.DataFrame) -> np.ndarray:
        return ((Z[self.cols] - self.mu) / self.sd).to_numpy(np.float32)

    def __call__(self, Z: pd.DataFrame) -> np.ndarray:
        x = torch.tensor(self._x(Z))
        with torch.no_grad():
            return np.mean([((m(x) - x) ** 2).mean(1).numpy() for m in self.models], axis=0)

    def save(self, path, **extra) -> None:
        """가중치·입력 열·표준화 기준·경보선을 저장한다. extra는 함께 저장할 값(예: 적응형 경보선)."""
        torch.save({"cols": self.cols, "mu": self.mu.to_dict(), "sd": self.sd.to_dict(), "threshold": self.threshold,
                    "epochs": self.epochs, "state_dicts": [m.state_dict() for m in self.models], "extra": extra}, path)

    @classmethod
    def load(cls, path) -> "ShotAE":
        """save()로 저장한 모델을 다시 만든다 (학습 없이 점수만 계산). 저장한 extra는 .extra에 있다."""
        d = torch.load(path, weights_only=False)
        self = cls.__new__(cls)
        self.cols, self.threshold, self.epochs, self.extra = d["cols"], d["threshold"], d["epochs"], d["extra"]
        self.mu, self.sd = pd.Series(d["mu"])[self.cols], pd.Series(d["sd"])[self.cols]
        self.models = []
        for sd in d["state_dicts"]:
            m = _AE(len(self.cols))
            m.load_state_dict(sd)
            self.models.append(m.eval())
        return self


def adaptive_ratio(stream: pd.DataFrame, raw: np.ndarray) -> pd.Series:
    """생산 흐름(product·session·ts 순서) 위의 raw 점수를 같은 세션 최근 기준 대비 비율로 바꾼다."""
    s = pd.Series(raw, index=stream.index)
    key = [stream["product"], stream["session"]]
    base = s.groupby(key).transform(lambda x: x.shift(BASE_GAP).rolling(BASE_WINDOW, min_periods=MIN_BASE).median())
    return s / base


def process_alarm(stream: pd.DataFrame, exceed: pd.Series) -> pd.Series:
    """공정 경보: 같은 세션에서 최근 ALARM_N샷 중 ALARM_K샷 이상 경보선을 넘으면 True."""
    cnt = exceed.astype(int).groupby([stream["product"], stream["session"]]).transform(
        lambda x: x.rolling(ALARM_N, min_periods=1).sum())
    return cnt >= ALARM_K
