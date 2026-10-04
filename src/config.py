"""경로·상수. 규칙의 근거는 docs/01_preprocessing.md, docs/02_data_audit.md."""
import os
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]


def _data_dir() -> Path:
    """데이터 폴더: 환경변수 MFG_DATA_DIR → 레포 안 dataset/ → 레포 옆 dataset/ 순서로 찾는다."""
    if os.environ.get("MFG_DATA_DIR"):
        return Path(os.environ["MFG_DATA_DIR"])
    for cand in (REPO / "dataset", REPO.parent / "dataset"):
        if cand.is_dir():
            return cand
    raise FileNotFoundError("dataset 폴더를 찾지 못함. MFG_DATA_DIR 환경변수로 지정하세요.")


DATA_DIR = _data_dir()
OUT_DIR = REPO / "outputs"


# 라벨 범위 (2026-10-04 결정): 주 결과는 대회 제공 라벨(provided)만. 추가 라벨(KAMP 원본) 포함은 보조(all).
#   미라벨은 두 범위 모두 같다 (사용하는 미라벨 샷은 전부 대회 제공 미라벨 파일 안에 있음).
LABEL_SCOPES = ("provided", "all")


def split_dir(scope: str = "provided"):
    return OUT_DIR / ("splits" if scope == "provided" else f"splits_{scope}")


def eval_dir(scope: str = "provided"):
    return OUT_DIR / ("eval" if scope == "provided" else f"eval_{scope}")


def scope_arg() -> str:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--scope", choices=LABEL_SCOPES, default="provided")
    return ap.parse_args().scope

# ---------------------------------------------------------------- 대상
EQUIP = "650톤-우진2호기"
PRODUCTS = ("CN7", "RG3")
STRING_COLUMNS = ["_id", "TimeStamp", "PART_FACT_PLAN_DATE", "PART_FACT_SERIAL",
                  "PART_NO", "PART_NAME", "EQUIP_CD", "EQUIP_NAME", "Reason"]
CONTEST_FILES = {  # 대회 제공 파일 (원본을 파일별로 표준화한 값)
    ("CN7", "labeled"): "moldset_labeled_cn7.csv",
    ("RG3", "labeled"): "moldset_labeled_rg3.csv",
    ("CN7", "unlabeled"): "moldset_unlabeled_cn7.csv",
    ("RG3", "unlabeled"): "moldset_unlabeled_rg3.csv",
}
EXPECTED = {"labeled_rows": 5230, "labeled_defects": 60, "provided_rows": 2393}

# ---------------------------------------------------------------- P5 평균 RPM 기록 배율
# CN7 마지막 290대 기록 10-27 05:48, 첫 29대 기록 10-29 04:34 → 이 시점 이전 값은 ÷10
RPM_CHANGE = pd.Timestamp("2020-10-28")
RPM_OLD_FORMAT_THRESHOLD = 100  # 운영 검문에서 시점 대신 쓰는 값 기준

# ---------------------------------------------------------------- P6 다른 기록 흐름
# 세 채널이 동시에 0 → 사이클 36~38초, 배럴 T7·절환 위치를 쓰는 별도 흐름 (결측 아님)
ZERO_COLS = ["Barrel_Temperature_1", "Mold_Temperature_3", "Mold_Temperature_4"]

# ---------------------------------------------------------------- P7 세팅 지문
# 클램프 열림 위치(소수 둘째 자리) = 걸려 있는 금형의 지문.
# 35.63은 BC3(사출 2.6초)와 X1(사출 10초 이상)이 같은 값을 써서 사출 시간으로 구분한다.
SETTING_BY_CLAMP = {
    647.99: "CN7", 652.0: "CN7",
    1.64: "RG3", 2.63: "RG3", 4.63: "RG3",
    34.64: "BC3",
    639.98: "JX1", 650.0: "JX1",
    76.63: "X2", 79.63: "X2",
    101.63: "X3", 106.63: "X3", 109.64: "X3",
    66.63: "X4",
}
SHARED_CLAMP_35 = 35.63
SHARED_CLAMP_SPLIT_INJECTION_TIME = 5.0

# ---------------------------------------------------------------- P10 입력 열
FEATS = [  # 대회 제공 파일의 24개 공정값
    "Injection_Time", "Filling_Time", "Plasticizing_Time", "Cycle_Time", "Clamp_Close_Time",
    "Cushion_Position", "Plasticizing_Position", "Clamp_Open_Position", "Max_Injection_Speed",
    "Max_Screw_RPM", "Average_Screw_RPM", "Max_Injection_Pressure", "Max_Switch_Over_Pressure",
    "Max_Back_Pressure", "Average_Back_Pressure", "Barrel_Temperature_1", "Barrel_Temperature_2",
    "Barrel_Temperature_3", "Barrel_Temperature_4", "Barrel_Temperature_5", "Barrel_Temperature_6",
    "Hopper_Temperature", "Mold_Temperature_3", "Mold_Temperature_4",
]
# CN7/RG3 실제 기록에서 (거의) 항상 0인 채널. Switch_Over_Position은 RG3 134행에만 드물게 값이 있음.
UNUSED_CHANNELS = ["Switch_Over_Position", "Barrel_Temperature_7"] + [
    f"Mold_Temperature_{i}" for i in (1, 2, 5, 6, 7, 8, 9, 10, 11, 12)]
# 정답이거나 정답에서 파생됐거나 식별·시간 정보라 입력에 넣지 않는 열
NON_INPUT = ["PassOrFail", "Reason", "ERR_FACT_QTY", "_id", "TimeStamp", "PART_FACT_PLAN_DATE",
             "PART_FACT_SERIAL", "PART_NO", "PART_NAME", "EQUIP_CD", "EQUIP_NAME"]

# ---------------------------------------------------------------- P11 배압
BACK_PRESSURE_NOTE = (
    "Max_Back_Pressure < Average_Back_Pressure 가 CN7·RG3 세팅에서 거의 전 행. 라벨 데이터는 열 이름을 "
    "바꾸면 모두 해소되지만 같은 설비의 BC3 등 다른 세팅은 원래대로 최대>평균이라 일괄 교환의 근거가 없다. "
    "비율·차이도 일정하지 않아 단위 배율 문제도 아니다. 라벨 기간 안에서는 비율이 일정(CN7 1.56~1.59, "
    "RG3 1.08~1.09)하므로 두 값을 그대로 입력에 쓰되, 차이·비율 파생 변수는 만들지 않는다."
)

# ---------------------------------------------------------------- 평가 분할 (docs/guide, docs/03_evaluation_report.md)
SEED = 42
BLOCK_GAP_MIN = 30          # 샷 간격이 이보다 길면 정지 후 재가동으로 보고 블록을 나눔
# embargo: 블록 내부 lag 자기상관(outputs/splits/lag_autocorr.csv)을 근거로 정함.
#   CN7: 빠른 변수는 lag 3~5에서 |r|<0.2. 금형온도처럼 느린 표류는 embargo로 못 막으므로 block_out이 담당.
#   RG3: 배압·배럴온도4·사출속도가 약 10샷 주기로 진동 → 2주기 = 20샷.
EMBARGO = {"CN7": 5, "RG3": 20}
MIN_TEST_SHOTS = 20         # 이보다 작은 블록은 평가 fold로 쓰지 않음 (판정보류, 학습에는 사용)
STARTUP_SHOTS = 20          # 블록 시작 후 이 샷 수까지는 가동 초기 플래그 (제외하지 않고 별도 집계용)
# 평가 불량에서 뺄 불량 사유. 초기허용불량(CN7 10/27, 추가 라벨에만 있음)의 뜻이 미확인이라 기본은 제외 없음.
#   해당 샷은 shots.csv에 eval_exclude로 표시하고 분할(학습·평가)에서 뺀다. order_idx는 유지해 embargo 계산은 그대로.
EVAL_EXCLUDE_REASONS: tuple = ()  # 비교용으로 ("초기허용불량",). 제공 라벨에는 해당 샷이 없음
EVENT_GAP = 3               # 같은 블록에서 불량 샷 간격이 이 값 이하면 같은 사건으로 묶음
