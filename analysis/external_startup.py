"""외부 참고: 가동 초기 안정화 길이 (KAMP '사출성형 예지보전 AI 데이터셋', 출처: KAMP/스마트제조혁신추진단)

python -m analysis.external_startup   (데이터: <DATA_DIR>/external/kamp56/data/InjectionMolding_Raw_Data.csv, 커밋 안 함)
라벨을 쓰지 않는다 (이 데이터의 PassOrFail은 통계 규칙으로 만든 것이라 사용하지 않음).

정의 (2026-10-04, 결과 보기 전 고정)
  Lot      : No_Shot이 0으로 돌아갈 때마다 새 Lot (데이터셋 가이드북과 같음). 1,000샷 이상 Lot만
  기준값   : Lot 후반 50% 샷의 중앙값, MAD×1.4826 (최소 = 그 변수의 기록 최소 단위)
  안정화   : 20샷 이동 중앙값이 기준값 ±3 MAD 안에 들어온 뒤 1,000샷까지 다시 벗어나지 않는 첫 샷
  변수군   : 온도 = 배럴 Z1~Z4, 호퍼 / 사이클 = 사이클 시간, 최대 사출압력, VP 압력, 최소 쿠션, 가소화 시간
             군의 안정화 = 군 안에서 가장 늦은 변수
  냉간 기동: 첫 샷 배럴 Z1이 기준값보다 20°C 이상 낮은 Lot
비교: 우리 데이터(CN7·RG3 정제 샷, 30분 간격 세션) 중 300샷 이상 세션에 같은 규칙 (1,000 대신 세션 길이까지)
결과: outputs/external/startup_{kamp56,ours}.csv
"""
import numpy as np
import pandas as pd

from src.config import DATA_DIR, OUT_DIR

WIN, K, MIN_LOT, HORIZON = 20, 3.0, 1000, 1000
EXT = {"temp": ["Barrel_Temp_Z1", "Barrel_Temp_Z2", "Barrel_Temp_Z3", "Barrel_Temp_Z4", "Hopper_Temp"],
       "cycle": ["Cycle_Time", "Injection_Peak_Press", "VP_Press", "Minimum_Cushion", "Plasticizing_Time"]}
OURS = {"temp": [f"Barrel_Temperature_{i}" for i in range(1, 7)] + ["Hopper_Temperature", "Mold_Temperature_3", "Mold_Temperature_4"],
        "cycle": ["Cycle_Time", "Max_Injection_Pressure", "Max_Switch_Over_Pressure", "Cushion_Position", "Plasticizing_Time"]}


def resolution(x: pd.Series) -> float:
    d = np.diff(np.unique(x.dropna().round(6)))
    return float(d[d > 0].min()) if (d > 0).any() else 0.0


def settle(x: np.ndarray, horizon: int, res: float) -> float:
    ref = x[len(x) // 2:]
    med = np.median(ref)
    mad = max(np.median(np.abs(ref - med)) * 1.4826, res)
    rm = pd.Series(x[:horizon]).rolling(WIN, min_periods=WIN).median().to_numpy()
    out = np.abs(rm - med) > K * mad
    out[:WIN - 1] = True
    bad = np.where(out)[0]
    return float(bad.max() + 1) if len(bad) else 0.0


def analyze(segments, groups, res, horizon_fn):
    rows = []
    for sid, seg in segments:
        h = horizon_fn(len(seg))
        row = {"segment": sid, "n": len(seg)}
        for g, cols in groups.items():
            st = {c: settle(seg[c].to_numpy(float), h, res[c]) for c in cols if seg[c].std() > 0}
            row[f"{g}_settle"] = max(st.values()) if st else 0.0
            row[f"{g}_last_var"] = max(st, key=st.get) if st else ""
        rows.append(row)
    return pd.DataFrame(rows)


def summary(df: pd.DataFrame, label: str) -> None:
    for g in ("temp", "cycle"):
        s = df[f"{g}_settle"]
        print(f"  {label} {g}: 중앙값 {s.median():.0f}샷, 사분위 {s.quantile(.25):.0f}~{s.quantile(.75):.0f}, 90% {s.quantile(.9):.0f} (n={len(s)})"
              f"  | 가장 늦은 변수: {df[f'{g}_last_var'].value_counts().head(2).to_dict()}")


def main() -> None:
    out = OUT_DIR / "external"
    out.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(DATA_DIR / "external" / "kamp56" / "data" / "InjectionMolding_Raw_Data.csv")
    d["lot"] = (d["No_Shot"] == 0).cumsum()
    res = {c: resolution(d[c]) for cols in EXT.values() for c in cols}
    lots = [(k, g.reset_index(drop=True)) for k, g in d.groupby("lot") if len(g) >= MIN_LOT]
    ext = analyze(lots, EXT, res, lambda n: HORIZON)
    first = {k: g["Barrel_Temp_Z1"].iloc[0] - g["Barrel_Temp_Z1"].iloc[len(g) // 2:].median() for k, g in lots}
    ext["cold_start"] = ext["segment"].map(first) <= -20
    ext.to_csv(out / "startup_kamp56.csv", index=False)
    print(f"[외부 #56] Lot {d['lot'].nunique()}개 중 {len(lots)}개 분석, 냉간 기동 {ext['cold_start'].sum()}개")
    summary(ext[ext["cold_start"]], "냉간 기동")
    summary(ext[~ext["cold_start"]], "온간 재시작")

    s = pd.read_parquet(OUT_DIR / "data" / "unlabeled_shots.parquet")
    lab = pd.read_parquet(OUT_DIR / "data" / "labeled_shots.parquet")
    s = pd.concat([s, lab], ignore_index=True).drop_duplicates(["product", "ts"]).sort_values(["product", "ts"])
    s["sess"] = (s.groupby("product")["ts"].diff().dt.total_seconds() / 60 > 30).cumsum()
    res_o = {c: resolution(s[c]) for cols in OURS.values() for c in cols}
    segs = [(f"{g['product'].iloc[0]}_{k}", g.reset_index(drop=True)) for k, g in s.groupby("sess") if len(g) >= 300]
    ours = analyze(segs, OURS, res_o, lambda n: n)
    ours["product"] = ours["segment"].str[:3]
    ours.to_csv(out / "startup_ours.csv", index=False)
    print(f"[우리 데이터] 300샷 이상 세션 {len(segs)}개")
    for p, g in ours.groupby("product"):
        summary(g, p)


if __name__ == "__main__":
    main()
