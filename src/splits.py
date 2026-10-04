"""평가 분할 3종 생성과 자기 검사 (docs/guide/eval_period_design_guide.md, 부록 §2~§5, §10).

결정 사항 (2026-10-04 합의):
- 구간: 라벨 5,230행 전체를 보간 구간으로 사용. 독립 외삽 평가 없음 (추가 라벨은 이미 모델 선택에 쓰였음).
- 평가 단위: 샷 (= 제품별 TimeStamp). 모든 샷에서 LH/RH의 24개 공정값이 같으므로 한쪽이라도 불량이면 샷 불량.
- 블록: 같은 제품에서 샷 간격이 30분을 넘으면 새 블록.
- 분할: forward(주) / block_out(보조) / group5(상한 진단). 모든 모델은 이 CSV만 읽는다.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from .config import (BLOCK_GAP_MIN, EQUIP, EVAL_EXCLUDE_REASONS, EVENT_GAP, MIN_TEST_SHOTS, SEED, STARTUP_SHOTS)
from .loading import read_raw

# 원본 공정값 25열 (대회 입력 24열 + 절환 위치). 같은 샷 확인·lag 자기상관·중복 대조에 쓴다.
PROCESS_COLS = [
    "Injection_Time", "Filling_Time", "Plasticizing_Time", "Cycle_Time", "Clamp_Close_Time",
    "Cushion_Position", "Switch_Over_Position", "Plasticizing_Position", "Clamp_Open_Position",
    "Max_Injection_Speed", "Max_Screw_RPM", "Average_Screw_RPM", "Max_Injection_Pressure",
    "Max_Switch_Over_Pressure", "Max_Back_Pressure", "Average_Back_Pressure",
    "Barrel_Temperature_1", "Barrel_Temperature_2", "Barrel_Temperature_3", "Barrel_Temperature_4",
    "Barrel_Temperature_5", "Barrel_Temperature_6", "Hopper_Temperature",
    "Mold_Temperature_3", "Mold_Temperature_4",
]


def build_shots(rows: pd.DataFrame) -> pd.DataFrame:
    # 샷 단위로 올리기 전에 LH/RH 공정값이 실제로 같은지 확인
    n_distinct = rows.groupby(["product", "ts"])[PROCESS_COLS].nunique().max(axis=1)
    assert (n_distinct <= 1).all(), "같은 샷 안에서 LH/RH 공정값이 다른 경우가 있음"

    # 평가 불량 = 제외 사유가 아닌 불량. 제외 사유만 있는 샷은 eval_exclude (분할에서 빠짐)
    rows = rows.assign(y_excl=rows["y"] * rows["Reason"].isin(EVAL_EXCLUDE_REASONS))
    rows = rows.assign(y=rows["y"] - rows["y_excl"])
    shots = (
        rows.groupby(["product", "ts"])
        .agg(n_parts=("y", "size"), n_bad_parts=("y", "sum"), n_excluded_bad_parts=("y_excl", "sum"),
             sides=("side", lambda s: "+".join(sorted(s))),
             bad_sides=("side", lambda s: "+".join(sorted(s[rows.loc[s.index, "y"] == 1]))),
             lots=("lot", lambda s: ";".join(sorted(set(s)))),
             setting_ok=("setting_ok", "all"),
             label_source=("label_source", "first"))  # 대회 파일 연결 기준 (preprocess P3)
        .reset_index()
        .sort_values(["product", "ts"], kind="mergesort")
    )
    shots["y"] = (shots["n_bad_parts"] > 0).astype(int)
    shots["eval_exclude"] = (shots["n_excluded_bad_parts"] > 0) & (shots["y"] == 0)
    shots["shot_id"] = shots["product"] + "_" + shots["ts"].dt.strftime("%Y%m%d%H%M%S")
    shots["order_idx"] = shots.groupby("product").cumcount()
    gap_min = shots.groupby("product")["ts"].diff().dt.total_seconds() / 60
    shots["block_id"] = (gap_min > BLOCK_GAP_MIN).groupby(shots["product"]).cumsum().astype(int)
    shots["pos_in_block"] = shots.groupby(["product", "block_id"]).cumcount()
    shots["startup"] = shots["pos_in_block"] < STARTUP_SHOTS
    shots["interval"] = "interpolation"  # B안: 전체 보간, 독립 외삽 없음

    # 사건 id: 같은 블록 안에서 EVENT_GAP 샷 이내로 이어진 불량 샷 묶음
    shots["event_id"] = ""
    for (prod, blk), g in shots[shots["y"] == 1].groupby(["product", "block_id"]):
        new_event = g["order_idx"].diff().fillna(EVENT_GAP + 1) > EVENT_GAP
        ids = new_event.cumsum()
        shots.loc[g.index, "event_id"] = [f"{prod}_b{blk}_e{i}" for i in ids]
    assert shots["shot_id"].is_unique
    return shots.reset_index(drop=True)


def lag_autocorr(rows: pd.DataFrame, shots: pd.DataFrame) -> pd.DataFrame:
    """embargo 근거: 블록 평균을 뺀 뒤(블록 간 수준 차 제거) 블록 내부 lag 자기상관."""
    out = []
    first = rows.groupby(["product", "ts"])[PROCESS_COLS].first().reset_index()
    first = first.merge(shots[["product", "ts", "block_id"]], on=["product", "ts"])
    for prod, g in first.groupby("product"):
        g = g.sort_values("ts")
        dev = g[PROCESS_COLS] - g.groupby("block_id")[PROCESS_COLS].transform("mean")
        for col in PROCESS_COLS:
            for lag in (1, 3, 5, 10, 20, 30):
                lagged = dev[col].groupby(g["block_id"]).shift(lag)
                ok = lagged.notna()
                a, b = dev.loc[ok, col], lagged[ok]
                r = np.corrcoef(a, b)[0, 1] if a.std() > 0 and b.std() > 0 else np.nan
                out.append({"product": prod, "variable": col, "lag": lag, "r": r})
    return pd.DataFrame(out)


def _mark_embargo(order: np.ndarray, test_mask: np.ndarray, embargo: int) -> np.ndarray:
    """평가 샷과 order_idx 거리가 embargo 이하인 비평가 샷."""
    test_idx = np.sort(order[test_mask])
    pos = np.searchsorted(test_idx, order)
    left = np.abs(order - test_idx[np.clip(pos - 1, 0, len(test_idx) - 1)])
    right = np.abs(order - test_idx[np.clip(pos, 0, len(test_idx) - 1)])
    return (~test_mask) & (np.minimum(left, right) <= embargo)


def make_forward(s: pd.DataFrame, embargo: int) -> list[pd.DataFrame]:
    folds = []
    for k in sorted(s["block_id"].unique()):
        test = (s["block_id"] == k).to_numpy()
        if k == 0 or test.sum() < MIN_TEST_SHOTS:
            continue
        past = (s["block_id"] < k).to_numpy()
        emb = _mark_embargo(s["order_idx"].to_numpy(), test, embargo) & past
        role = np.where(test, "test", np.where(emb, "embargo", np.where(past, "train", "")))
        folds.append(s.assign(split="forward", fold=f"fwd_b{k}", role=role))
    return folds


def make_forward_all(s: pd.DataFrame, embargo: int) -> list[pd.DataFrame]:
    """설계 B (2026-10-04 승인): 비지도 모델 주 평가. 블록 0을 포함한 모든 블록을 forward로 평가한다.
    라벨 학습 샷은 forward와 같고(블록 0은 0개), 정상 기준은 unlabeled_cutoffs의 미라벨이 채운다."""
    folds = []
    for k in sorted(s["block_id"].unique()):
        test = (s["block_id"] == k).to_numpy()
        if test.sum() < MIN_TEST_SHOTS:
            continue
        past = (s["block_id"] < k).to_numpy()
        emb = _mark_embargo(s["order_idx"].to_numpy(), test, embargo) & past
        role = np.where(test, "test", np.where(emb, "embargo", np.where(past, "train", "")))
        folds.append(s.assign(split="forward_all", fold=f"fa_b{k}", role=role))
    return folds


def unlabeled_cutoffs(split_df: pd.DataFrame, unl: pd.DataFrame, embargo: int) -> pd.DataFrame:
    """forward_all fold마다 학습에 쓸 수 있는 미라벨의 마지막 시각.
    평가 블록 시작 이전 미라벨 중 마지막 embargo샷은 뺀다 (미라벨이 평가 블록 직전 1분에 끝나는 경우가 있음)."""
    rows = []
    for fold, g in split_df[split_df["split"] == "forward_all"].groupby("fold", sort=False):
        t0 = g.loc[g["role"] == "test", "ts"].min()
        ts = np.sort(unl.loc[unl["ts"] < t0, "ts"].to_numpy())
        n = max(len(ts) - embargo, 0)
        rows.append({"fold": fold, "t0": t0, "unl_cutoff": ts[n - 1] if n else pd.NaT,
                     "unl_train_shots": n, "unl_embargo_shots": len(ts) - n})
    return pd.DataFrame(rows)


def make_block_out(s: pd.DataFrame, embargo: int) -> list[pd.DataFrame]:
    folds = []
    for k in sorted(s["block_id"].unique()):
        test = (s["block_id"] == k).to_numpy()
        if test.sum() < MIN_TEST_SHOTS:
            continue
        emb = _mark_embargo(s["order_idx"].to_numpy(), test, embargo)
        role = np.where(test, "test", np.where(emb, "embargo", "train"))
        folds.append(s.assign(split="block_out", fold=f"blk_b{k}", role=role))
    return folds


def make_group5(s: pd.DataFrame) -> list[pd.DataFrame]:
    # 샷 단위라 그룹 = 샷. 쌍 누수만 막는 낙관적 상한선 (단독 보고 금지)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = []
    for i, (_, te) in enumerate(skf.split(s, s["y"])):
        role = np.full(len(s), "train", dtype=object)
        role[te] = "test"
        folds.append(s.assign(split="group5", fold=f"g5_{i}", role=role))
    return folds


def assert_no_leak(split_df: pd.DataFrame, embargo: int, cutoffs: pd.DataFrame | None = None,
                   unl: pd.DataFrame | None = None) -> None:
    """부록 §4 자기 검사. 실패하면 중단. forward_all은 라벨 학습이 비어도 되고, 대신 미라벨 cutoff를 검사한다."""
    for (split, fold), g in split_df.groupby(["split", "fold"]):
        tr, te = g[g["role"] == "train"], g[g["role"] == "test"]
        assert len(te) > 0 and (len(tr) > 0 or split == "forward_all"), f"빈 fold: {split}/{fold}"
        if split == "forward_all":
            c = cutoffs.set_index("fold").loc[fold]
            assert c["unl_train_shots"] > 0, f"미라벨 학습 0: {fold}"
            assert c["unl_cutoff"] < te["ts"].min(), f"미라벨 미래 유입: {fold}"
            between = ((unl["ts"] > c["unl_cutoff"]) & (unl["ts"] < te["ts"].min())).sum()
            assert between >= min(embargo, c["unl_embargo_shots"]), f"미라벨 이웃 누수: {fold}"
            assert not unl["ts"].isin(split_df["ts"]).any(), "미라벨에 라벨 중복 샷"
        assert set(tr["shot_id"]).isdisjoint(te["shot_id"]), f"쌍 누수: {split}/{fold}"
        if split in ("forward", "forward_all", "block_out") and embargo > 0 and len(tr):
            te_idx = np.sort(te["order_idx"].to_numpy())
            tr_idx = tr["order_idx"].to_numpy()
            pos = np.searchsorted(te_idx, tr_idx)
            d = np.minimum(np.abs(tr_idx - te_idx[np.clip(pos - 1, 0, len(te_idx) - 1)]),
                           np.abs(tr_idx - te_idx[np.clip(pos, 0, len(te_idx) - 1)]))
            assert (d > embargo).all(), f"이웃 누수: {split}/{fold}"
        if split in ("forward", "forward_all") and len(tr):
            assert tr["ts"].max() < te["ts"].min(), f"미래 정보 유입: {split}/{fold}"


def fold_summary(split_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (prod, split, fold), g in split_df.groupby(["product", "split", "fold"], sort=False):
        tr, te = g[g["role"] == "train"], g[g["role"] == "test"]
        status = "평가 가능"
        if split == "forward_all":
            status = "비지도 주 평가" if te["y"].sum() else "오탐률만 측정"
        elif tr["y"].sum() == 0:
            status = "판정보류: 학습 불량 0"
        elif te["y"].sum() == 0:
            status = "오탐률만 측정"
        rows.append({
            "product": prod, "split": split, "fold": fold,
            "train_shots": len(tr), "train_bad_shots": int(tr["y"].sum()),
            "embargo_shots": int((g["role"] == "embargo").sum()),
            "test_shots": len(te), "test_bad_shots": int(te["y"].sum()),
            "test_bad_parts": int(te["n_bad_parts"].sum()),
            "test_events": te.loc[te["y"] == 1, "event_id"].nunique(),
            "test_startup_bad_shots": int((te["y"].astype(bool) & te["startup"]).sum()),
            "test_period": f"{te['ts'].min():%m-%d %H:%M} ~ {te['ts'].max():%m-%d %H:%M}",
            "status": status,
        })
    return pd.DataFrame(rows)


def unlabeled_duplicates(rows: pd.DataFrame) -> pd.DataFrame:
    """미라벨 파일 안에 다른 _id로 다시 들어 있는 라벨 샷 (부록 §3: 학습 전 제거 대상)."""
    cols = ["_id", "TimeStamp", "PART_NAME", "EQUIP_NAME"] + PROCESS_COLS
    u = read_raw("unlabeled_data.csv")[cols]
    u = u[(u["EQUIP_NAME"] == EQUIP) & u["PART_NAME"].str.contains("CN7|RG3")].copy()
    u["ts"] = pd.to_datetime(u["TimeStamp"])
    # 미라벨 원본과 비교하므로 RPM은 보정 전 원값(rpm_raw)으로 맞춘다
    key = rows.assign(Average_Screw_RPM=rows["rpm_raw"])
    key = key[["ts", "PART_NAME"] + PROCESS_COLS].drop_duplicates(["ts", "PART_NAME"])
    m = u.merge(key, on=["ts", "PART_NAME"], suffixes=("", "_lab"))
    same = np.all([np.isclose(m[c], m[c + "_lab"]) for c in PROCESS_COLS], axis=0)
    assert same.all(), "시각·품목은 같은데 공정값이 다른 미라벨 행이 있음 — 수동 확인 필요"
    m["product"] = m["PART_NAME"].str[:3]
    return m[["_id", "product", "TimeStamp", "PART_NAME"]]
