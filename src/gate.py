"""운영용 입력 검문: 점수를 매기기 전에 학습 범위 밖 기록을 거른다 (docs/01_preprocessing.md 3장)."""
import numpy as np
import pandas as pd

from .cleaning import setting_name
from .config import RPM_OLD_FORMAT_THRESHOLD

GATE_REASONS = {
    "second_stream": "다른 기록 흐름 (배럴 T1·금형 T3·T4 동시 0)",
    "setting_mismatch": "세팅 확인 필요 (클램프 열림 위치가 계획 품목의 세팅이 아님)",
    "invalid_cycle": "기록 오류 (Cycle_Time ≤ 0)",
}


def input_gate(df: pd.DataFrame, product: str | pd.Series | None = None) -> pd.DataFrame:
    """원 단위 기록을 검문한다. 원본은 바꾸지 않고 복사본을 돌려준다.

    - product: 계획 품목('CN7'/'RG3'). 없으면 PART_NAME 앞 3글자를 쓴다.
    - 반환 열: gate("score"/"skip"), gate_reason(skip 사유 코드), rpm_rescaled(÷10 적용 여부)
    - 평균 RPM이 100을 넘으면 예전 기록 방식(×10)으로 보고 ÷10 한다. 학습 데이터에는 시점 기준(P5)을
      썼지만 운영에서는 시점을 알 수 없으므로 값 기준을 쓴다. 두 기준은 CN7/RG3 세팅 기록에서 결과가 같다.
    - skip 행은 점수를 매기지 않고, 검사 예산 k%의 분모에서도 뺀다.
    """
    out = df.copy()
    if product is None:
        product = out["PART_NAME"].str[:3]
    planned = pd.Series(product, index=out.index)
    out["rpm_rescaled"] = out["Average_Screw_RPM"] > RPM_OLD_FORMAT_THRESHOLD
    out.loc[out["rpm_rescaled"], "Average_Screw_RPM"] = out.loc[out["rpm_rescaled"], "Average_Screw_RPM"] / 10
    setting = setting_name(out)
    reason = np.select(
        [setting.eq("second_stream"), setting.ne(planned), out["Cycle_Time"] <= 0],
        ["second_stream", "setting_mismatch", "invalid_cycle"], default="")
    out["gate_reason"] = reason
    out["gate"] = np.where(reason == "", "score", "skip")
    return out
