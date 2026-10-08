"""외부·운영 요소 테이블 (기상·시각·운영). python -m src.world.factors

  W 기상 : 이슬점, 상대습도, 외기온도 (Open-Meteo 재분석, 울산 35.54N 129.31E, 시간 단위)
           공장 위치는 가이드북에 없음. 울산 가정 근거: 수행기관 UNIST, 같은 변수명을 쓴 Jung et al. 2021의 '울산 사출 업체'
  T 시각 : 시(sin, cos), 주말 여부
  S 운영 : 세션 시작 후 경과(분, log1p), 세션 직전 정지 길이(분, log1p), 생산지시 교체 후 경과 샷 수(log1p)
  모두 학습 분할 기준으로 표준화. 사용처: world.lot_risk(습도 RR), bench.sim(시험장 습도)
결과: outputs/world/factors.parquet
"""
import numpy as np
import pandas as pd

from src.config import data_file
from .model import OUT

GROUPS = {"W": ["dew", "rh", "temp"], "T": ["hour_sin", "hour_cos", "weekend"], "S": ["since_start", "idle_before"],
          "O": ["since_order"]}   # O (v3): 생산지시 교체 후 경과 샷 수 (log1p). 급변의 42%가 교체 직후 50샷에 몰림 (factors2)
ALL = sum(GROUPS.values(), [])


def build():
    df = pd.read_parquet(OUT / "shots.parquet", columns=["stream", "session", "split", "ts", "gap_s", "lot"])
    w = pd.read_csv(data_file("external/weather/ulsan_2020_hourly.csv"), parse_dates=["time"]).set_index("time")
    hr = df["ts"].dt.floor("h")
    f = pd.DataFrame(index=df.index)
    f["dew"], f["rh"], f["temp"] = (w.reindex(hr)[c].to_numpy() for c in ("dew_point_2m", "relative_humidity_2m", "temperature_2m"))
    h = df["ts"].dt.hour + df["ts"].dt.minute / 60
    f["hour_sin"], f["hour_cos"] = np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24)
    f["weekend"] = (df["ts"].dt.dayofweek >= 5).astype(float)
    t0 = df.groupby(["stream", "session"])["ts"].transform("min")
    f["since_start"] = np.log1p((df["ts"] - t0).dt.total_seconds() / 60)
    first_gap = df["gap_s"].where(df.groupby(["stream", "session"]).cumcount() == 0)
    f["idle_before"] = np.log1p(first_gap.groupby([df["stream"], df["session"]]).transform("first").fillna(0) / 60)
    new_order = df.groupby("stream")["lot"].transform(lambda x: x.ne(x.shift()))
    f["since_order"] = np.log1p(df.assign(k=new_order.astype(int)).groupby("stream")["k"].cumsum().pipe(
        lambda c: df.groupby([df["stream"], c]).cumcount()))
    tr = df["split"] == "train"
    for c in ALL:
        f[c] = (f[c] - f.loc[tr, c].mean()) / (f.loc[tr, c].std() + 1e-9)
    f.to_parquet(OUT / "factors.parquet", index=False)
    print(f.describe().round(2).T[["mean", "std", "min", "max"]].to_string(), f"\n기상 결측 {f['dew'].isna().mean():.2%}")


if __name__ == "__main__":
    build()
