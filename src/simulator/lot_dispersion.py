"""로트 불량률 분포: history matching 보정 목표 재현 (보고서 4.2.2). python -m src.simulator.lot_dispersion

로트 불량률 분포 4종(불량률 중앙값, 불량 0 로트 비율, 로트 간 로그 불량률 SD, 과분산)은 history matching v5의 보정 목표다.
그래서 이 표는 독립 검증이 아니라 '선별한 156조합이 목표를 얼마나 재현하는지'를 보여 준다(보고서 4.2.3 현실성 검증에는 넣지 않음).
  실측 목표: src.simulator.priors.TARGETS_V4B — KAMP 원본 다른 제품 로트(로트 = 생산지시 구간, 100~400샷, 로트 10개 이상 제품)의
             제품별 지표의 중앙값과 사분위. 목표값 계산 스크립트는 남아 있지 않고 값만 고정되어 있다.
  가상    : history matching v5 통과 조합(outputs/simulator/v5/hm_accepted.csv)의 같은 지표 (조합마다 CN7·RG3 각 20일, 같은 로트 정의)
결과: outputs/simulator/lot_dispersion.csv
"""
import numpy as np
import pandas as pd

from src.config import OUT_DIR
from src.simulator.priors import TARGETS_V4B

ROWS = {"불량률 중앙값": ("log_lot_rate", np.exp), "불량 0 로트 비율": ("zero_frac", None),
        "로트 간 로그 불량률 SD": ("lot_lograte_sd", None), "과분산": ("log_overdisp", np.exp)}


def main():
    A = pd.read_csv(OUT_DIR / "simulator" / "v5" / "hm_accepted.csv")
    out = []
    for name, (col, f) in ROWS.items():
        f = f or (lambda x: x)
        q = A[col].quantile([0.05, 0.5, 0.95]).to_numpy()
        out.append({"지표": name, "실측 목표": float(f(TARGETS_V4B[col][0])), "통과 조합 중앙값": float(f(q[1])),
                    "통과 조합 5%": float(f(q[0])), "통과 조합 95%": float(f(q[2])), "통과 조합 수": len(A)})
    t = pd.DataFrame(out)
    t.to_csv(OUT_DIR / "simulator" / "lot_dispersion.csv", index=False)
    pd.set_option("display.width", 200)
    print("[로트 불량률 분포: 보정 목표 vs history matching v5 통과 조합]")
    print(t.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
