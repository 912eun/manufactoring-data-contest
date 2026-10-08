"""1단계: 여러 사출기·제품의 공정 흐름을 하나의 샷 시퀀스 데이터로 통합. python -m src.world.data

출처
  - KAMP 원본 unlabeled_data.csv 전체 (사출기 13대, 제품 80종). 같은 24개 변수 체계
  - CN7·RG3 실제 흐름은 레포 전처리 결과(outputs/data/*_shots.parquet: RPM 보정, 다른 기록 흐름·세팅 불일치 제외) + 라벨 샷
흐름(stream) = (설비명, 제품, 0값 센서 패턴). 같은 설비명에 다른 기록 흐름이 섞여 있어(예: 36~38초 사이클 흐름)
  0값 패턴으로 나눈다. 흐름마다 시각 간격 = 기록된 사이클 시간인지 확인한다.
분할 (2026-10-04 승인)
  train : 흐름 약 85% (CN7·RG3 실제 흐름 제외) + CN7·RG3 실제 흐름의 2020-10-16 이전
  val   : 흐름 약 15%를 통째로 보류 (흐름 단위, seed 42). 처음 보는 설비·제품 일반화 확인
  test  : CN7·RG3 실제 흐름의 2020-10-16 이후 (라벨 샷 포함). 라벨은 검증에만 사용
전처리
  - 흐름 안 robust z: (값 − 중앙값) / max(MAD×1.4826, 기록 해상도). 기준 구간: train·val 흐름 = 흐름 전체,
    CN7·RG3 = 10/16 이전. |z| > 50은 50으로 자름
    (val을 앞 20%로 하면 뒤쪽 척도가 달라 9%가 ±50에 잘림 → 척도 통계만 흐름 전체로 변경. 라벨 무관)
  - 흐름에서 항상 0인 열은 마스크(결측)
  - 세션: 30분 넘게 끊기면 새 세션
결과: outputs/world/{shots.parquet, streams.csv}
"""
import numpy as np
import pandas as pd

from src.cleaning import load_external_rows, load_labeled_rows
from src.config import FEATS, OUT_DIR, SEED
from src.loading import read_raw

OUT = OUT_DIR / "world"
MIN_SHOTS, VAL_FRAC, GAP_MIN, ZCLIP, TEST_START = 500, 0.15, 30, 50.0, pd.Timestamp("2020-10-16")
OURS_EQUIP = "650톤-우진2호기"


def resolution(x: np.ndarray) -> float:
    u = np.unique(np.round(x[np.isfinite(x)], 6))
    d = np.diff(u)
    d = d[d > 0]
    return float(d.min()) if len(d) else 1.0


def other_streams() -> pd.DataFrame:
    u = read_raw("unlabeled_data.csv")
    u = u[u["Cycle_Time"] > 0].copy()
    u["ts"] = pd.to_datetime(u["TimeStamp"])
    u["product"] = u["PART_NAME"].str.replace(r"[ ,]*\b(LH|RH)\b.*$", "", regex=True).str.strip()
    u["zpat"] = (u[FEATS] == 0).astype(int).astype(str).agg("".join, axis=1)
    u["lot"] = u["EQUIP_NAME"] + "|" + u["PART_FACT_PLAN_DATE"].astype(str) + "|" + u["PART_FACT_SERIAL"].astype(str)
    # CN7·RG3 실제 흐름(0값 없는 흐름)은 레포 전처리본으로 대체
    ours = (u["EQUIP_NAME"] == OURS_EQUIP) & u["product"].str[:3].isin(["CN7", "RG3"]) & (u["zpat"] == "0" * len(FEATS))
    u = u[~ours]
    sh = (u.groupby(["EQUIP_NAME", "product", "zpat", "ts"], as_index=False)
          .agg(**{c: (c, "first") for c in FEATS}, lot=("lot", "first"), err=("ERR_FACT_QTY", "first"), parts=("PART_NAME", "size")))
    sh["stream"] = sh["EQUIP_NAME"] + " / " + sh["product"] + " / z" + sh["zpat"].str.count("1").astype(str)
    sh = sh.rename(columns={"EQUIP_NAME": "equip"})
    return sh


def our_streams() -> pd.DataFrame:
    # 현재 전처리 출력 기준 (2026-10-04 팀 데이터 구성): 라벨 = 제공 기간, 외삽셋 = 10/27~11/06, 비라벨
    u = pd.read_parquet(OUT_DIR / "data" / "unlabeled_shots.parquet")
    lab = pd.read_parquet(OUT_DIR / "data" / "labeled_shots.parquet").assign(label_source="provided")
    ext = pd.read_parquet(OUT_DIR / "data" / "external_shots.parquet").assign(label_source="external")
    rows = pd.concat([load_labeled_rows(), load_external_rows()])
    reason = rows.query("y == 1").groupby(["product", "ts"])["Reason"].agg(lambda r: "+".join(sorted(set(r))))
    lab = pd.concat([lab, ext], ignore_index=True).merge(reason.rename("reason"), on=["product", "ts"], how="left")
    s = pd.concat([u.assign(y=np.nan), lab], ignore_index=True).drop_duplicates(["product", "ts"], keep="last")
    s = s[s["setting_ok"]]
    s["equip"], s["zpat"] = OURS_EQUIP, "0" * len(FEATS)
    s["stream"] = "OURS / " + s["product"]
    s["lot"] = s["lots"].str.split(";").str[0]
    return s[["equip", "product", "zpat", "ts", "stream", "lot", "y", "reason"] + FEATS]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    oth, ours = other_streams(), our_streams()
    n_per = oth.groupby("stream").size()
    oth = oth[oth["stream"].isin(n_per[n_per >= MIN_SHOTS].index)]
    df = pd.concat([oth, ours], ignore_index=True).sort_values(["stream", "ts"]).reset_index(drop=True)

    # 분할
    rng = np.random.default_rng(SEED)
    others = sorted(oth["stream"].unique())
    val = set(rng.choice(others, int(round(len(others) * VAL_FRAC)), replace=False))
    df["split"] = np.where(df["stream"].isin(val), "val", "train")
    is_ours = df["stream"].str.startswith("OURS")
    df.loc[is_ours & (df["ts"] >= TEST_START), "split"] = "test"

    # 흐름 점검: 시각 간격 vs 기록 사이클
    df["gap_s"] = df.groupby("stream")["ts"].diff().dt.total_seconds()
    df["session"] = (df["gap_s"].isna() | (df["gap_s"] > GAP_MIN * 60)).groupby(df["stream"]).cumsum().astype(int)
    df["pos"] = df.groupby(["stream", "session"]).cumcount()

    # 흐름 안 robust z (기준 구간만으로 통계)
    rows, Z = [], np.full((len(df), len(FEATS)), np.nan)
    for st, g in df.groupby("stream", sort=False):
        if st.startswith("OURS"):
            ref = g[g["ts"] < TEST_START]
        else:                       # train·val 흐름: 흐름 전체로 척도만 계산 (라벨 무관)
            ref = g
        X, R = g[FEATS].to_numpy(float), ref[FEATS].to_numpy(float)
        med = np.median(R, 0)
        res = np.array([resolution(R[:, j]) for j in range(len(FEATS))])
        mad = np.maximum(np.median(np.abs(R - med), 0) * 1.4826, res)
        mask = (R == 0).all(0)
        z = np.clip((X - med) / mad, -ZCLIP, ZCLIP)
        z[:, mask] = np.nan
        Z[g.index] = z
        gap = g["gap_s"][(g["gap_s"] > 0) & (g["gap_s"] < 600)]
        rows.append({"stream": st, "equip": g["equip"].iloc[0], "product": g["product"].iloc[0], "split": g["split"].iloc[-1],
                     "shots": len(g), "sessions": g["session"].nunique(), "masked_vars": int(mask.sum()),
                     "cycle_recorded": float(g["Cycle_Time"].median()), "cycle_gap": float(gap.median()) if len(gap) else np.nan,
                     "lots": g["lot"].nunique(), "lots_with_err": int((g.groupby("lot")["err"].first() > 0).sum()) if "err" in g else 0})
    for j, c in enumerate(FEATS):
        df[f"z_{c}"] = Z[:, j]
    streams = pd.DataFrame(rows)
    streams["cycle_ok"] = (streams["cycle_gap"] / streams["cycle_recorded"]).between(0.8, 1.25)
    streams.to_csv(OUT / "streams.csv", index=False)
    df.drop(columns=["zpat"]).to_parquet(OUT / "shots.parquet", index=False)

    print(f"흐름 {len(streams)}개, 샷 {len(df):,}개, 사출기 {streams['equip'].nunique()}대, 제품 {streams['product'].nunique()}종")
    print(df.groupby("split").agg(shots=("ts", "size"), streams=("stream", "nunique"), sessions=("session", "size")).assign(
        sessions=df.groupby("split").apply(lambda g: g.groupby(["stream", "session"]).ngroups)).to_string())
    print("사이클 일치 흐름:", f"{streams['cycle_ok'].mean():.0%}", "| 마스크된 변수 수 분포:", streams["masked_vars"].value_counts().to_dict())
    t = df[df["split"] == "test"]
    print(f"평가(test): 샷 {len(t):,}, 라벨 샷 {t['y'].notna().sum():,}, 불량 샷 {int(t['y'].sum())}",
          t.loc[t["y"] == 1, "reason"].value_counts().to_dict())


if __name__ == "__main__":
    main()
