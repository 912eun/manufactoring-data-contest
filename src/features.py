"""상대 특징 `_rz` (팀원 코드 기반 + 수정). 기본 모델 입력(FEATS)에는 넣지 않는다.

정의: 현재 샷을 뺀 직전 window샷의 중앙값과 MAD로 계산한 robust z, ±clip으로 자름.
    rz = (x − median(prev)) / max(1.4826 × MAD(prev), 기록 최소 단위)

팀원 원본 대비 수정 (근거: docs/04_relative_features.md)
  1. 샷 단위 입력만 받는다. 행 단위(LH/RH 2행)로 계산하면 직전 행의 49.8%가 같은 샷의 짝이라
     "현재 샷을 빼고 평소를 계산"하는 의도가 깨진다 → (product, ts)가 중복이면 중단.
  2. 정제된 샷(outputs/data/*_shots.parquet)만 쓴다. 0값 행(다른 기록 흐름)이 섞이면 직전 샷이 다른 장치 기록이 된다.
  3. 품목별·시간순으로 계산한다 (품목 사이를 넘지 않음).
  4. MAD 하한 = 변수의 기록 최소 단위. MAD=0이면 1e-6으로 나눠 조금만 달라도 ±10이 되던 문제를 막는다
     (CN7 클램프 위치·RPM 등 4~7개 변수에서 MAD=0이 절반 이상).
  5. 기본 window를 300 → 30으로. W=300은 재가동·설정 변경 후 약 150샷 동안 경보가 쏟아진다
     (미라벨에서 이벤트 후 30~150샷 포화율 0.44 → W30에서 0.02, 일별 상위 10% 쏠림 2.3배 → 1.4배).
  6. reset(구간 id)을 주면 구간마다 기준을 새로 잡는다 (재가동·설정 변경 시 리셋).

주의
  - min_periods=30이면 MAD 계산에도 30개가 필요해 실제로는 약 60샷 이력부터 값이 나온다. 그 전은 NaN(판정보류).
  - 라벨 평가에서 rz는 불량보다 재가동 후 예열 상태를 잡았다 (가동 초기 규칙과 같은 성능). 불량 순위 입력보다는
    공정 상태 모니터링(운영 경보) 용도로 권장.
"""
import numpy as np
import pandas as pd

from .config import FEATS


def recording_resolution(df: pd.DataFrame, cols: list[str] = FEATS, decimals: int = 3) -> dict:
    """변수별 기록 최소 단위 = 서로 다른 값 사이의 가장 작은 간격 (부동소수 오차는 decimals로 정리)."""
    res = {}
    for c in cols:
        u = np.unique(np.round(df[c].to_numpy(float), decimals))
        d = np.diff(u)
        res[c] = float(d[d > 0].min()) if (d > 0).any() else 1.0
    return res


def rolling_rz(shots: pd.DataFrame, cols: list[str] = FEATS, window: int = 30, min_periods: int = 30,
               clip: float = 10.0, reset: pd.Series | None = None, resolution: dict | None = None) -> pd.DataFrame:
    """샷 단위 DataFrame에 `<col>_rz` 열을 계산해 돌려준다 (입력과 같은 index).

    shots: product, ts, cols를 가진 정제된 샷 표. (product, ts)가 유일해야 한다.
    reset: 구간 id (예: 재가동·설정 변경마다 증가하는 값). 주면 품목×구간마다 기준을 새로 잡는다.
    resolution: 변수별 MAD 하한. 없으면 shots에서 계산한다. 학습·운영에서 같은 값을 쓰려면 미리 계산해 넘긴다.
    """
    assert not shots.duplicated(["product", "ts"]).any(), "샷 단위가 아님: (product, ts) 중복 — LH/RH 행을 샷으로 묶은 뒤 계산"
    res = resolution or recording_resolution(shots, cols)
    order = shots.sort_values(["product", "ts"], kind="mergesort")
    keys = [order["product"]] if reset is None else [order["product"], reset.loc[order.index]]
    out = []
    for _, g in order.groupby(keys, sort=False):
        o = pd.DataFrame(index=g.index)
        for c in cols:
            prev = g[c].shift(1)                                   # 현재 샷 제외
            med = prev.rolling(window, min_periods=min_periods).median()
            mad = (prev - med).abs().rolling(window, min_periods=min_periods).median()
            scale = np.maximum(1.4826 * mad, res[c])               # MAD 하한
            o[f"{c}_rz"] = ((g[c] - med) / scale).clip(-clip, clip)
        out.append(o)
    return pd.concat(out).loc[shots.index]


def production_stream(out_dir=None) -> pd.DataFrame:
    """정제된 비라벨·보간·외삽 샷을 합친 생산 흐름. 라벨 열은 넣지 않는다 (비지도 기준·가동 위치 계산용).

    보간 라벨 샷은 비라벨 파일에서 중복으로 빠져 있으므로 합쳐야 실제 생산 순서가 복원된다.
    세션 = 같은 품목에서 샷 간격이 BLOCK_GAP_MIN분을 넘으면 새로 시작. pos_in_session = 세션 안 순서(0부터).
    주의: 라벨 블록 시작은 생산 세션 시작이 아니다 (예: CN7 10/16 라벨 블록은 세션 65번째 샷부터).
    """
    from .config import BLOCK_GAP_MIN, OUT_DIR
    d = (out_dir or OUT_DIR) / "data"
    parts = [pd.read_parquet(d / f"{k}_shots.parquet")[["product", "ts"] + FEATS].assign(src=k)
             for k in ("unlabeled", "labeled", "external")]
    s = pd.concat(parts, ignore_index=True).sort_values(["product", "ts"], kind="mergesort")
    assert not s.duplicated(["product", "ts"]).any(), "생산 흐름에 같은 샷이 두 번 있음"
    gap = s.groupby("product")["ts"].diff().dt.total_seconds().div(60)
    s["session"] = (gap.isna() | (gap > BLOCK_GAP_MIN)).groupby(s["product"]).cumsum().astype(int)
    s["pos_in_session"] = s.groupby(["product", "session"]).cumcount()
    return s.reset_index(drop=True)


def restart_segments(shots: pd.DataFrame, gap_minutes: float = 30) -> pd.Series:
    """재가동(같은 품목에서 샷 간격 > gap_minutes)마다 증가하는 구간 id. rolling_rz(reset=...)에 넘긴다."""
    order = shots.sort_values(["product", "ts"], kind="mergesort")
    gap = order.groupby("product")["ts"].diff().dt.total_seconds().gt(gap_minutes * 60)
    return gap.groupby(order["product"]).cumsum().loc[shots.index]
