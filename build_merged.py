"""병합데이터셋 생성 (단독 실행 스크립트)

대회 파일 4개와 KAMP 원본 3개만 있으면, 다른 코드·중간 산출물 없이 병합데이터셋 7개 파일을 처음부터 만든다.
src/ 를 import하지 않으므로 이 파일만 따로 떼어 줘도 돌아간다. 열 설명: docs/06_merged_dataset.md
  labeled_{cn7,rg3}_병합.csv     대회 라벨 파일 + 원본 메타정보
  unlabeled_{cn7,rg3}_병합.csv   대회 비라벨 파일 + 원본 메타정보
  external_{cn7,rg3}_병합.csv    원본에만 있는 기간(외삽 테스트셋), 대회 라벨 좌표로 변환
  00_요약.csv

입력 폴더(--data)에 있어야 하는 파일 (KAMP 「사출성형기 AI 데이터셋」 공식 배포본의 dataset 폴더에 모두 들어 있다)
  기본값은 팀 레포와 같다: 환경변수 MFG_DATA_DIR → 레포 안 dataset/ → 레포 옆 ../dataset/
  moldset_labeled_cn7.csv, moldset_labeled_rg3.csv, moldset_unlabeled_cn7.csv, moldset_unlabeled_rg3.csv   대회 파일
  labeled_data.csv, unlabeled_data.csv, moldset_labeled.csv(대회 행 ↔ 원본 _id 대응표)                     KAMP 원본

실행:  python build_merged.py [--data <입력 폴더>] [--out <저장 폴더>]   (저장 기본값: outputs/merged/)
필요 패키지: numpy, pandas

처리 순서 (예전에 로컬 스크립트 여러 개로 나뉘어 있던 원본 매칭·외삽셋·세팅 표시 과정을 한 파일로 합친 것)
  1. 표준화식 복원: 대회 라벨 값 z = a·x + b. 원본 값 x는 이산 격자라, 대회 값 전체를 원본 격자에 올리는 (a, b)를 열마다 찾는다.
  2. 행 매칭: (a, b)가 하나로 정해진 열로 1차 매칭 → 매칭된 행으로 전 열 (a, b)를 다시 맞춤 → 전 열 일치로 확정.
  3. 샷·좌우 배정: 대회 행 = 원본 샷(같은 TimeStamp의 LH·RH). 두 행은 공정값이 같아 값으로는 좌우를 못 가르므로,
     공식 대응표(moldset_labeled.csv의 _id)가 가리키는 행으로 확정한다. 그 행이 값 매칭한 샷 안에 있는지 검증한다.
  4. 비라벨: 공식 unlabeled_data.csv 첫 열이 대회 비라벨 인덱스와 같다 → 행 번호로 바로 붙인다.
     대회 라벨 샷과 같은 시각의 비라벨 행 = 중복(dup_of_competition_labeled).
  5. 외삽셋: 대회 라벨에 없는 원본 기간을 2의 표준화식으로 대회 좌표로 옮기고, 원본의 2중 적재를 제거한다.
  6. 금형 세팅: 원값 Clamp_Open_Position(소수 둘째 자리)을 지문으로 setting, setting_ok를 붙인다(팀 레포 src/cleaning.py 와 같은 규칙).
"""
import argparse
import io
import itertools
import os
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PRODUCTS = ["cn7", "rg3"]
FEATS = ["Injection_Time", "Filling_Time", "Plasticizing_Time", "Cycle_Time", "Clamp_Close_Time",
         "Cushion_Position", "Plasticizing_Position", "Clamp_Open_Position", "Max_Injection_Speed",
         "Max_Screw_RPM", "Average_Screw_RPM", "Max_Injection_Pressure", "Max_Switch_Over_Pressure",
         "Max_Back_Pressure", "Average_Back_Pressure", "Barrel_Temperature_1", "Barrel_Temperature_2",
         "Barrel_Temperature_3", "Barrel_Temperature_4", "Barrel_Temperature_5", "Barrel_Temperature_6",
         "Hopper_Temperature", "Mold_Temperature_3", "Mold_Temperature_4"]
SESSION_GAP_MIN = 30          # 시각순 샷 간격이 이보다 길면 새 생산 세션
# 6개 센서 원값이 동시에 0 = 다른 설비의 데이터 흐름(결측 아님)
ZERO_BLOCK = ["Max_Screw_RPM", "Average_Screw_RPM", "Average_Back_Pressure", "Barrel_Temperature_1",
              "Mold_Temperature_3", "Mold_Temperature_4"]

# ---- 금형 세팅 규칙 (팀 레포 src/config.py, src/cleaning.py setting_name 과 같다) ----
ZERO_COLS = ["Barrel_Temperature_1", "Mold_Temperature_3", "Mold_Temperature_4"]   # 동시에 0 → second_stream
SETTING_BY_CLAMP = {
    647.99: "CN7", 652.0: "CN7",
    1.64: "RG3", 2.63: "RG3", 4.63: "RG3",
    34.64: "BC3",
    639.98: "JX1", 650.0: "JX1",
    76.63: "X2", 79.63: "X2",
    101.63: "X3", 106.63: "X3", 109.64: "X3",
    66.63: "X4",
}
SHARED_CLAMP_35 = 35.63                    # BC3(사출 2.6초)와 X1(사출 10초 이상)이 같이 쓰는 값
SHARED_CLAMP_SPLIT_INJECTION_TIME = 5.0


# =============================================================== 읽기
def fix_text(s):
    # 원본 파일은 인코딩이 섞여 있다: latin1로 읽고 문자열만 utf-8로 다시 디코딩
    return s.encode("latin1").decode("utf-8", "replace") if isinstance(s, str) else s


def default_data_dir() -> Path | None:
    """팀 레포(src/config.py)와 같은 순서: MFG_DATA_DIR → 레포 안 dataset/ → 레포 옆 ../dataset/."""
    if os.environ.get("MFG_DATA_DIR"):
        return Path(os.environ["MFG_DATA_DIR"])
    for cand in (HERE / "dataset", HERE.parent / "dataset"):
        if cand.is_dir():
            return cand
    return None


def _gz(path: Path) -> Path:
    """원본이 없으면 레포에 올린 압축본(.gz)을 쓴다 (GitHub 100MB 제한)."""
    gz = path.with_name(path.name + ".gz")
    return gz if not path.exists() and gz.exists() else path


def read_original(data: Path) -> pd.DataFrame:
    """KAMP 원본 labeled_data.csv. orig_row = 파일 행 위치(0부터)."""
    o = pd.read_csv(data / "labeled_data.csv", encoding="latin1", dtype={"_id": str})
    for c in ["PART_NAME", "EQUIP_NAME", "Reason", "PART_FACT_PLAN_DATE"]:
        o[c] = o[c].map(fix_text)
    o["TimeStamp"] = pd.to_datetime(o["TimeStamp"])
    o["side"] = o.PART_NAME.str.contains("LH").map({True: "LH", False: "RH"})
    o["prod"] = o.PART_NAME.str[:3]
    o["orig_row"] = range(len(o))
    o["order_key"] = o.PART_FACT_PLAN_DATE.str[:10] + "|" + o.PART_FACT_SERIAL.astype(int).astype(str) + "|" + o.PART_NAME
    return o


def read_unlabeled_original(data: Path) -> pd.DataFrame:
    """KAMP 원본 unlabeled_data.csv. 인덱스(첫 열) = 대회 비라벨 파일의 인덱스."""
    cols = {"Unnamed: 0", "TimeStamp", "PART_NAME", "EQUIP_NAME", "PART_FACT_PLAN_DATE", "PART_FACT_SERIAL",
            "ERR_FACT_QTY", "Clamp_Open_Position", "Injection_Time", *ZERO_BLOCK, *ZERO_COLS}
    u = pd.read_csv(_gz(data / "unlabeled_data.csv"), encoding="latin1", low_memory=False, usecols=lambda c: c in cols)
    for c in ["PART_NAME", "EQUIP_NAME", "PART_FACT_PLAN_DATE"]:
        u[c] = u[c].map(fix_text)
    u = u.set_index("Unnamed: 0")
    u["TimeStamp"] = pd.to_datetime(u.TimeStamp)
    u["side"] = u.PART_NAME.str.contains("LH").map({True: "LH", False: "RH"})
    u["order_key"] = u.PART_FACT_PLAN_DATE.str[:10] + "|" + u.PART_FACT_SERIAL.astype(int).astype(str) + "|" + u.PART_NAME
    return u


def read_id_map(data: Path) -> pd.Series:
    """공식 대응표: 대회 라벨 파일 인덱스(Unnamed: 0, CN7·RG3 공통 번호) → 원본 labeled_data.csv 의 _id."""
    k = pd.read_csv(data / "moldset_labeled.csv", encoding="latin1", usecols=["Unnamed: 0", "_id"], dtype={"_id": str})
    assert k["Unnamed: 0"].is_unique
    return k.set_index("Unnamed: 0")["_id"]


def read_comp(data: Path, prod: str, labeled: bool, exact: bool = False) -> pd.DataFrame:
    """대회 파일. exact=True면 값 손실 없이 읽는다(다시 쓰면 원래 텍스트와 같은 값). 매칭 계산은 기본 파서로 한다."""
    kind = "labeled" if labeled else "unlabeled"
    return pd.read_csv(data / f"moldset_{kind}_{prod}.csv", index_col=0,
                       float_precision="round_trip" if exact else None)


# =============================================================== 1~3. 대회 라벨 ↔ 원본 매칭
def affine_grid(comp: pd.DataFrame, o: pd.DataFrame) -> dict:
    """열마다 대회 값 전체를 원본 격자에 올리는 (a, b)를 찾는다. 해가 하나인 열만 (a, b)를 돌려준다."""
    out = {}
    for f in FEATS:
        zv, xv = np.sort(comp[f].unique()), np.sort(o[f].unique())
        if len(zv) < 2:
            continue
        sols = []
        for i, j in itertools.combinations(range(len(xv)), 2):      # 대회 최솟값·최댓값이 원본의 어떤 쌍에 대응
            a = (zv[-1] - zv[0]) / (xv[j] - xv[i])
            b = zv[0] - a * xv[i]
            back = (zv - b) / a
            if np.abs(back[:, None] - xv[None, :]).min(1).max() < 1e-3:
                sols.append((a, b))
        uniq = []
        for s in sols:
            if not any(abs(s[0] - u[0]) < 1e-9 and abs(s[1] - u[1]) < 1e-6 for u in uniq):
                uniq.append(s)
        if len(uniq) == 1:
            out[f] = uniq[0]
    return out


def match_rows(comp: pd.DataFrame, o: pd.DataFrame, grid: dict):
    """대회 라벨 행마다 원본 후보 행 목록과, 전 열 표준화식 {열: (a, b)}을 돌려준다."""
    uniq_cols = [f for f in FEATS if f in grid]
    back = comp[uniq_cols].copy()
    for f in uniq_cols:
        back[f] = ((comp[f] - grid[f][1]) / grid[f][0]).round(2)
    o_r = o.copy()
    for f in uniq_cols:
        o_r[f] = o_r[f].round(2)
    kd = o_r.groupby(uniq_cols).orig_row.apply(list).to_dict()
    cand = [kd.get(tuple(r), []) for r in back.itertuples(index=False)]

    # 1차 후보가 한 값으로 모이는 행들로 전 열 (a, b)를 다시 맞춘다
    ob = o.set_index("orig_row")
    affine = {}
    for f in FEATS:
        xs, zs = [], []
        for z, c in zip(comp[f], cand):
            vals = ob.loc[c, f].unique() if c else []
            if len(vals) == 1:
                xs.append(vals[0]); zs.append(z)
        xs, zs = np.array(xs), np.array(zs)
        if len(np.unique(xs)) > 1:
            affine[f] = tuple(np.polyfit(xs, zs, 1))
    # 원래 파이프라인은 (a, b)를 CSV로 저장했다가 pandas 기본 파서로 다시 읽어 외삽셋 변환에 썼다.
    # 기본 파서는 끝자리(1e-11 이하)가 달라질 수 있어, 기존 병합 파일과 바이트까지 같게 그 과정을 그대로 거친다.
    ab = pd.read_csv(io.StringIO(pd.DataFrame(affine, index=["a", "b"]).T.to_csv()), index_col=0)
    affine = {f: (ab.loc[f, "a"], ab.loc[f, "b"]) for f in ab.index}

    # 2차: 1차 후보 안에서 전 열이 맞는 원본 행만 남긴다
    fit_cols = list(affine)
    a = np.array([affine[f][0] for f in fit_cols]); b = np.array([affine[f][1] for f in fit_cols])
    final = []
    for i, c in enumerate(cand):
        if not c:
            final.append([]); continue
        sub = o[o.orig_row.isin(c)]
        ok = np.abs(sub[fit_cols].values * a + b - comp.iloc[i][fit_cols].values.astype(float)).max(1) < 1e-4
        final.append(sub.orig_row.values[ok].tolist())
    return final, affine


def assign_sides(cands: pd.DataFrame, orig: pd.DataFrame, id_by_comp: pd.Series) -> pd.DataFrame:
    """대회 행 → 원본 행. 값 매칭으로 찾은 샷(LH·RH 후보) 안에서, 공식 대응표(moldset_labeled.csv의 _id)가
    가리키는 행으로 좌우를 확정한다. 같은 샷의 두 행은 공정값이 같아 값만으로는 좌우를 가를 수 없다.
    side_by = label: 두 행 라벨이 달라 라벨로도 같은 결과가 나옴 / _id: 공식 대응표로만 확정."""
    ob = orig.set_index("orig_row")
    rows_by_id = orig.groupby("_id").orig_row.apply(set)      # 원본의 2중 적재 때문에 한 _id가 여러 행일 수 있다
    cands = cands.assign(ts=[ob.loc[c, "TimeStamp"].min() for c in cands.cand_list])
    out = []
    for (prod, ts), g in cands.groupby(["prod", "ts"], sort=False):
        rows = sorted(set(sum(g.cand_list.tolist(), [])))
        g = g.sort_values("comp_index")
        assign = []
        for ci in g.comp_index:
            hit = sorted(rows_by_id[id_by_comp[ci]] & set(rows))
            assert len(hit) == 1, f"공식 대응표 행이 값 매칭 샷 안에 하나가 아님: {prod} {ci}"
            assign.append(hit[0])
        assert len(set(assign)) == len(assign), f"한 원본 행에 대회 행 둘이 배정됨: {prod} {ts}"
        labs = g.PassOrFail.tolist()
        how = "label" if len(labs) == 2 and sum(labs) == 1 else "_id"
        for ci, lab, orow in zip(g.comp_index, labs, assign):
            o = ob.loc[orow]
            out.append(dict(prod=prod, comp_index=ci, PassOrFail=lab, orig_row=orow, TimeStamp=o.TimeStamp,
                            side=o.side, orig_PassOrFail=o.PassOrFail, Reason=o.Reason, PART_NAME=o.PART_NAME, side_by=how))
    m = pd.DataFrame(out).sort_values(["prod", "comp_index"])
    assert (m.PassOrFail == (m.orig_PassOrFail == "N").astype(int)).all(), "대회 라벨과 원본 라벨이 다른 행이 있음"
    return m


# =============================================================== 공통
def sessions(ts: pd.Series, prefix: str) -> pd.Series:
    """시각 순으로 정렬했을 때 간격이 SESSION_GAP_MIN분을 넘으면 새 세션."""
    t = pd.Series(ts.unique()).sort_values().reset_index(drop=True)
    sid = (t.diff().dt.total_seconds().div(60) > SESSION_GAP_MIN).cumsum()
    return ts.map(dict(zip(t, prefix + "_S" + sid.astype(str).str.zfill(2))))


def setting_name(df: pd.DataFrame) -> pd.Series:
    """행마다 걸려 있던 금형 세팅. 다른 기록 흐름은 'second_stream', 목록에 없는 값은 'unknown'."""
    clamp = df["Clamp_Open_Position"].round(2)
    name = clamp.map(SETTING_BY_CLAMP).fillna("unknown")
    name = name.mask(clamp.eq(SHARED_CLAMP_35),
                     np.where(df["Injection_Time"] < SHARED_CLAMP_SPLIT_INJECTION_TIME, "BC3", "X1"))
    return name.mask((df[ZERO_COLS] == 0).all(axis=1), "second_stream")


def add_setting(out: pd.DataFrame, raw: pd.DataFrame, keys, prod: str) -> pd.DataFrame:
    """원본 원값(keys로 찾은 행)에 세팅 규칙을 적용해 setting, setting_ok 열을 붙인다."""
    setting = setting_name(raw.loc[keys]).to_numpy()
    return out.assign(setting=setting, setting_ok=(setting == prod.upper()))


def save(df: pd.DataFrame, outdir: Path, name: str) -> None:
    # 첫 열 머리글은 'Unnamed: 0'(대회 파일을 pandas로 읽었을 때와 같은 이름)
    df.to_csv(outdir / name, encoding="utf-8-sig", index_label="Unnamed: 0")
    print("saved", name, df.shape)


# =============================================================== 파일별 조립
def build_labeled(p, data, m, ob, err_by_order):
    L = read_comp(data, p, labeled=True, exact=True)
    m = m.set_index("comp_index")
    add = pd.DataFrame(index=L.index)
    add["shot_id"] = p + "_" + m.TimeStamp.dt.strftime("%Y%m%d_%H%M%S")
    add["TimeStamp"] = m.TimeStamp
    add["session"] = sessions(add.TimeStamp, p.upper())
    add["PART_NAME"] = m.PART_NAME
    add["side"] = m.side
    add["side_by"] = m.side_by
    add["Reason"] = m.Reason
    add["order_key"] = ob.loc[m.orig_row, "order_key"].values
    add["ERR_FACT_QTY"] = add.order_key.map(err_by_order)
    add["orig_row"] = m.orig_row
    add["in_unlabeled"] = m.in_unlabeled
    add["unlabeled_index"] = m.unlabeled_index
    assert (L.PassOrFail.values == m.PassOrFail.loc[L.index].values).all()
    out = add_setting(pd.concat([L, add], axis=1), ob, m.orig_row.loc[L.index].to_numpy(), p)
    return out, dict(fails=int(out.PassOrFail.sum()), err_missing=int(out.ERR_FACT_QTY.isna().sum()))


def build_unlabeled(p, data, t, u, err_by_order):
    U = read_comp(data, p, labeled=False, exact=True)
    um = t.set_index("uidx").loc[U.index]
    add = pd.DataFrame(index=U.index)
    add["shot_id"] = p + "_" + um.TimeStamp.dt.strftime("%Y%m%d_%H%M%S")
    add["TimeStamp"] = um.TimeStamp
    add["session"] = sessions(add.TimeStamp, p.upper())
    add["PART_NAME"] = um.PART_NAME
    add["side"] = um.side
    add["EQUIP_NAME"] = um.EQUIP_NAME
    add["order_key"] = um.order_key
    add["ERR_FACT_QTY"] = um.order_key.map(err_by_order)      # 지시 최종값(지시 안에서 바뀐 1건은 max)
    add["ERR_FACT_QTY_row"] = um.ERR_FACT_QTY                 # 그 행에 기록된 값 그대로
    add["sensor_zero_block"] = (u.loc[U.index, ZERO_BLOCK] == 0).all(axis=1).values
    add["dup_of_competition_labeled"] = um.dup_of_competition_labeled
    add["label_from_original"] = um.label_from_original
    add["Reason"] = um.Reason
    out = add_setting(pd.concat([U, add], axis=1), u, U.index.to_numpy(), p)
    assert ((out.setting == "second_stream") == out.sensor_zero_block).all(), p
    return out, dict(zero_block=int(out.sensor_zero_block.sum()), dup_labeled=int(out.dup_of_competition_labeled.sum()),
                     labeled_rows=int(out.label_from_original.notna().sum()))


def build_external(p, data, m, orig, ob, affine):
    """대회 라벨에 없는 원본 기간을 대회 라벨과 같은 표준화식으로 옮긴다."""
    Lc = read_comp(data, p, labeled=True)
    F = [c for c in Lc.columns if c not in ("PassOrFail", "Clamp_Open_Position")]
    o = orig[orig["prod"] == p.upper()].copy()
    z = o[F].copy()
    for f in F:
        z[f] = affine[f][0] * o[f] + affine[f][1]
    # 검증: 대회에 들어간 원본 행은 변환값이 대회 값과 같아야 한다
    zz = z.set_index(o.orig_row).loc[m.orig_row, F].values
    assert np.abs(zz - Lc.loc[m.comp_index, F].values).max() < 1e-6, f"표준화식 불일치: {p}"
    keep = ~o.TimeStamp.isin(set(m.TimeStamp))
    e = pd.concat([o.loc[keep, ["TimeStamp", "side", "Reason", "orig_row", "PassOrFail"]], z.loc[keep]], axis=1)
    e = e.drop_duplicates(subset=["TimeStamp", "side"] + F + ["PassOrFail"])    # 원본의 2중 적재 제거
    assert not e.duplicated(subset=["TimeStamp", "side"]).any()
    E = e.sort_values(["TimeStamp", "side"]).reset_index(drop=True)

    # Average_Screw_RPM 은 10/29부터 1/10 단위로 기록되므로 뺀다. Clamp_Open_Position 은 대회 라벨에서 상수라 없다.
    feat_cols = [c for c in F if c != "Average_Screw_RPM"]
    o_ext = ob.loc[E.orig_row]
    out = pd.DataFrame({"PassOrFail": (E.PassOrFail == "N").astype(int).values}, index=E.orig_row.values)
    out = pd.concat([out, E[feat_cols].set_index(out.index)], axis=1)
    out["shot_id"] = (p + "_" + E.TimeStamp.dt.strftime("%Y%m%d_%H%M%S")).values
    out["TimeStamp"] = E.TimeStamp.values
    out["session"] = sessions(out.TimeStamp, p.upper() + "_EXT").values
    out["PART_NAME"] = o_ext.PART_NAME.values
    out["side"] = E.side.values
    out["Reason"] = E.Reason.values
    out["order_key"] = o_ext.order_key.values
    out["orig_row"] = E.orig_row.values
    out["day"] = E.TimeStamp.dt.date.astype(str).values
    out = add_setting(out, ob, out.orig_row.to_numpy(), p)
    return out, dict(fails=int(out.PassOrFail.sum()))


def main() -> None:
    ap = argparse.ArgumentParser(description="병합데이터셋 생성")
    ap.add_argument("--data", type=Path, default=default_data_dir(),
                    help="moldset_*_{cn7,rg3}.csv 4개와 labeled_data.csv, unlabeled_data.csv, moldset_labeled.csv 가 있는 폴더"
                         " (기본: MFG_DATA_DIR → dataset/ → ../dataset/)")
    ap.add_argument("--out", type=Path, default=HERE / "outputs" / "merged", help="저장 폴더 (기본: outputs/merged/)")
    args = ap.parse_args()
    data, outdir = args.data, args.out
    if data is None:
        ap.error("입력 폴더를 찾지 못함. --data 또는 MFG_DATA_DIR 환경변수로 지정하세요.")
    outdir.mkdir(parents=True, exist_ok=True)

    orig = read_original(data)
    ob = orig.set_index("orig_row")
    print("원본 unlabeled_data.csv 읽는 중...")
    u = read_unlabeled_original(data)

    # 1~3. 대회 라벨 ↔ 원본 매칭
    maps, affines = {}, {}
    for p in PRODUCTS:
        comp = read_comp(data, p, labeled=True)
        o = orig[orig["prod"] == p.upper()]
        cand, affines[p] = match_rows(comp, o, affine_grid(comp, o))
        assert all(cand), f"원본 후보가 없는 대회 행이 있음: {p}"
        maps[p] = pd.DataFrame({"prod": p, "comp_index": comp.index, "PassOrFail": comp.PassOrFail.values,
                                "cand_list": cand})
    m_all = assign_sides(pd.concat(maps.values(), ignore_index=True), orig, read_id_map(data))

    # 4. 비라벨: 행 번호로 원본 메타정보를 붙이고, 대회 라벨 샷과 같은 시각이면 중복으로 표시
    ts_tables = []
    for p in PRODUCTS:
        idx = read_comp(data, p, labeled=False).index
        x = u.loc[idx]
        m = m_all[m_all["prod"] == p]
        idx_by_ts = pd.Series(idx, index=x.TimeStamp.values).groupby(level=0).apply(lambda s: ";".join(map(str, s.values)))
        m_all.loc[m.index, "unlabeled_index"] = m.TimeStamp.map(idx_by_ts)
        m_all.loc[m.index, "in_unlabeled"] = m.TimeStamp.isin(idx_by_ts.index)
        t = pd.DataFrame({"prod": p, "uidx": idx, "TimeStamp": x.TimeStamp.values, "PART_NAME": x.PART_NAME.values,
                          "side": x.side.values, "EQUIP_NAME": x.EQUIP_NAME.values, "order_key": x.order_key.values,
                          "ERR_FACT_QTY": x.ERR_FACT_QTY.values})
        t["dup_of_competition_labeled"] = t.TimeStamp.isin(set(m.TimeStamp))
        # 같은 시각·같은 좌우의 원본 라벨(대회 라벨 기간과 겹치는 행에만 있다)
        L = orig[orig["prod"] == p.upper()].drop_duplicates(["TimeStamp", "side"])[["TimeStamp", "side", "PassOrFail", "Reason"]]
        t = t.merge(L, on=["TimeStamp", "side"], how="left")
        t["label_from_original"] = t.pop("PassOrFail").map({"Y": 0, "N": 1})
        ts_tables.append(t)
    T = pd.concat(ts_tables, ignore_index=True)
    # ERR_FACT_QTY 는 생산지시 단위 값. 지시 안에서 값이 바뀌는 1건(RG3 10/22 #10 RH)은 최종값(max)을 쓴다
    err_by_order = T.groupby(["prod", "order_key"]).ERR_FACT_QTY.max().droplevel("prod")
    m_all["in_unlabeled"] = m_all.in_unlabeled.astype(bool)

    # 5~6. 파일 조립
    summary = []
    for p in PRODUCTS:
        m = m_all[m_all["prod"] == p]
        results = [("labeled", *build_labeled(p, data, m, ob, err_by_order)),
                   ("unlabeled", *build_unlabeled(p, data, T[T["prod"] == p], u, err_by_order)),
                   ("external", *build_external(p, data, m, orig, ob, affines[p]))]
        for kind, out, stats in results:
            name = f"{kind}_{p}_병합.csv"
            save(out, outdir, name)
            summary.append(dict(file=name, rows=len(out), shots=out.shot_id.nunique(), sessions=out.session.nunique(),
                                start=out.TimeStamp.min(), end=out.TimeStamp.max(), **stats))

    S = pd.DataFrame(summary)
    S.to_csv(outdir / "00_요약.csv", index=False, encoding="utf-8-sig")
    print(S.to_string(index=False))


if __name__ == "__main__":
    main()
