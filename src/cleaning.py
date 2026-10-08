"""P2~P3, P5~P13: 대상 한정, 라벨·메타, 단위 보정, 제외 플래그, 샷 묶기."""
import numpy as np
import pandas as pd

from .config import (EQUIP, EXPECTED, FEATS, NON_INPUT, PRODUCTS, RPM_CHANGE, SETTING_BY_CLAMP,
                     SHARED_CLAMP_35, SHARED_CLAMP_SPLIT_INJECTION_TIME, UNUSED_CHANNELS, ZERO_COLS)
from .loading import provided_label_ids, read_raw


def setting_name(df: pd.DataFrame) -> pd.Series:
    """P7: 행마다 걸려 있던 세팅 이름. 다른 기록 흐름은 'second_stream', 목록에 없는 값은 'unknown'."""
    clamp = df["Clamp_Open_Position"].round(2)
    name = clamp.map(SETTING_BY_CLAMP).fillna("unknown")
    name = name.mask(clamp.eq(SHARED_CLAMP_35),
                     np.where(df["Injection_Time"] < SHARED_CLAMP_SPLIT_INJECTION_TIME, "BC3", "X1"))
    return name.mask((df[ZERO_COLS] == 0).all(axis=1), "second_stream")


def _target(df: pd.DataFrame) -> pd.DataFrame:
    """P2: 650톤-우진2호기, CN7/RG3."""
    return df[(df["EQUIP_NAME"] == EQUIP) & df["PART_NAME"].str[:3].isin(PRODUCTS)].copy()


def _common(df: pd.DataFrame) -> pd.DataFrame:
    # P3
    df["product"] = df["PART_NAME"].str[:3]
    df["side"] = df["PART_NAME"].str.extract(r"\b(RH|LH)\b", expand=False)
    df["ts"] = pd.to_datetime(df["TimeStamp"], errors="raise")
    df["lot"] = df["PART_FACT_PLAN_DATE"].str[:10] + "|" + df["PART_FACT_SERIAL"] + "|" + df["side"]
    assert df["side"].isin(["LH", "RH"]).all(), "RH/LH를 추출하지 못한 행이 있음"
    assert np.isfinite(df[FEATS].to_numpy(float)).all(), "공정값에 결측·무한값이 있음"
    # P5
    df["rpm_raw"] = df["Average_Screw_RPM"]
    pre = df["ts"] < RPM_CHANGE
    df.loc[pre, "Average_Screw_RPM"] = df.loc[pre, "Average_Screw_RPM"] / 10
    # P6
    df["second_stream"] = (df[ZERO_COLS] == 0).all(axis=1)
    # P7
    df["setting"] = setting_name(df)
    df["setting_ok"] = df["setting"] == df["product"]
    # P8
    df["invalid_cycle"] = df["Cycle_Time"] <= 0
    return df


def _original_labeled() -> tuple[pd.DataFrame, pd.DataFrame]:
    """원본 labeled_data.csv 를 (제공 기간, 이후 기간)으로 나눈다.

    제공 = 대회 라벨 파일이 _id로 가리키는 원본 행. 이후 = 원본에만 있는 나머지 행(외삽셋).
    """
    df = _common(_target(read_raw("labeled_data.csv")))
    df["y"] = df["PassOrFail"].map({"Y": 0, "N": 1})
    assert df["y"].notna().all(), "PassOrFail에 Y/N 외 값이 있음"
    df["y"] = df["y"].astype(int)
    assert not df["second_stream"].any() and not df["invalid_cycle"].any()
    provided = df["_id"].isin(provided_label_ids())
    lab, ext = df[provided].reset_index(drop=True), df[~provided].reset_index(drop=True)
    assert len(lab) == EXPECTED["labeled_rows"] and lab["y"].sum() == EXPECTED["labeled_defects"]
    assert len(ext) == EXPECTED["external_rows"] and ext["y"].sum() == EXPECTED["external_defects"]
    end = lab.groupby("product")["ts"].max()
    assert (ext["ts"] > ext["product"].map(end)).all(), "외삽셋 행이 제공 라벨 기간 안에 있음"
    return lab, ext


def load_labeled_rows() -> pd.DataFrame:
    """P3: 라벨 행 = 대회 제공 라벨 파일에 원본을 붙인 것(제공 기간)만."""
    return _original_labeled()[0]


def load_external_rows() -> pd.DataFrame:
    """P3: 외삽셋 = 원본에만 있는 제공 기간 이후의 라벨 행. 학습·분할에 쓰지 않는다."""
    return _original_labeled()[1]


def load_unlabeled_rows(labeled: pd.DataFrame | None = None) -> pd.DataFrame:
    df = _common(_target(read_raw("unlabeled_data.csv")))
    if labeled is None:
        labeled = load_labeled_rows()
    # P9: 미라벨 파일 안에 다른 _id로 다시 들어 있는 라벨 샷. 샷(품목+시각) 단위로 본다:
    # 같은 샷의 LH·RH는 공정값이 같으므로, 라벨에 한쪽만 있어도 미라벨의 다른 쪽까지 누수다.
    key = set(zip(labeled["product"], labeled["ts"]))
    df["dup_of_labeled"] = [k in key for k in zip(df["product"], df["ts"])]
    # P9 점검: 품목·시각이 같다고 지운 행이 정말 같은 샷인지 공정값으로 확인 (절환 위치 포함 25개, RPM은 양쪽 모두 P5 보정 후)
    cols = FEATS + ["Switch_Over_Position"]
    dup = df[df["dup_of_labeled"]]
    lab = labeled.drop_duplicates(["product", "ts"]).set_index(["product", "ts"])[cols]
    ref = lab.reindex(pd.MultiIndex.from_frame(dup[["product", "ts"]]))
    assert np.isclose(dup[cols].to_numpy(float), ref.to_numpy(float)).all(), \
        "샷(품목·시각)은 같은데 공정값이 다른 미라벨 행이 있음 — 수동 확인 필요"
    df["usable"] = df["setting_ok"] & ~df["invalid_cycle"] & ~df["dup_of_labeled"]
    return df.reset_index(drop=True)


def check_rpm(df: pd.DataFrame) -> None:
    """P5 점검: 원래 세팅 행에서 보정 전 값이 변경 시점 앞뒤로 정확히 290대/29대로 갈리는지."""
    s = df[df["setting_ok"]]
    pre, post = s[s["ts"] < RPM_CHANGE], s[s["ts"] >= RPM_CHANGE]
    assert (pre["rpm_raw"] > 100).all() and (post["rpm_raw"] < 100).all(), "RPM 변경 시점이 감사 결과와 다름"
    assert (s["Average_Screw_RPM"] <= s["Max_Screw_RPM"] * 1.05).mean() > 0.99, "보정 후에도 평균>최대 다수"


def check_channels(df: pd.DataFrame) -> None:
    """P10 점검: 미사용 채널은 원래 세팅 행에서 99% 이상 0이어야 한다."""
    real = df[df["setting_ok"]]
    for c in UNUSED_CHANNELS:
        assert (real[c] == 0).mean() > 0.99, f"미사용 채널로 둔 {c}에 값이 자주 있음"
    assert not set(FEATS) & set(UNUSED_CHANNELS + NON_INPUT)


def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    """P12 (선택): 해석용 파생 변수. 기본 입력(FEATS)에는 넣지 않는다. 계산 불가 행은 NaN.
    금형 T3/T4를 LH/RH 센서로 가정하지 않고, 배럴 온도차를 불량 원인으로 단정하지 않는다."""
    df = df.copy()
    for name, a, b in [("mold_T3_minus_T4", "Mold_Temperature_3", "Mold_Temperature_4"),
                       ("barrel_T1_minus_T6", "Barrel_Temperature_1", "Barrel_Temperature_6")]:
        df[name] = (df[a] - df[b]).where((df[a] > 0) & (df[b] > 0))
    ok = (df["Filling_Time"] > 0) & (df["Cycle_Time"] > 0)
    df["filling_fraction"] = (df["Filling_Time"] / df["Cycle_Time"]).where(ok)
    return df


def to_shots(rows: pd.DataFrame) -> pd.DataFrame:
    """P13: 부품 행(LH/RH) → 샷 행. 같은 샷의 LH/RH는 24개 공정값이 같아야 하며, 다르면 중단."""
    key = ["product", "ts"]
    assert (rows.groupby(key)[FEATS].nunique().max(axis=1) <= 1).all(), "같은 샷 안에서 공정값이 다름"
    agg = {c: (c, "first") for c in FEATS}
    agg |= {"n_parts": ("side", "size"), "sides": ("side", lambda s: "+".join(sorted(s))),
            "setting": ("setting", "first"), "setting_ok": ("setting_ok", "all"),
            "lots": ("lot", lambda s: ";".join(sorted(set(s))))}
    if "y" in rows:
        agg |= {"y": ("y", "max"), "n_bad_parts": ("y", "sum")}
    return rows.groupby(key).agg(**agg).reset_index()
