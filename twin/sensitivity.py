"""비용 가정 민감도: python -m twin.sensitivity
규칙 정책은 비용과 무관하게 행동하므로, 같은 시뮬레이션 횟수(검사·유출·청소·점검)로 비용만 다시 계산한다.
결과: outputs/twin/sensitivity_costs.csv (비용 가정별 정책 순위)
"""
import json

import pandas as pd

from src.config import OUT_DIR
from .experiments import POLICIES, evaluate
from .sim import RAND_TRAIN

OUT = OUT_DIR / "twin"


def main() -> None:
    best = json.loads((OUT / "e4_best_rules.json").read_text())
    pols = {"규칙 최적 (센서 없음)": best["best_no_sensor"], "규칙 최적 (센서)": best["best_sensor"],
            **{k: v for k, v in POLICIES.items() if k != "P0 검사 없음"}}
    df = evaluate(pols, RAND_TRAIN, n_days=200, seed0=500)
    df.to_csv(OUT / "sensitivity_raw.csv", index=False)
    rows = []
    for c_esc in (10, 30, 100):
        for c_clean in (20, 100, 300):
            cost = df["inspected"] + c_esc * df["escaped"] + c_clean * df["cleans"] + 10 * df["dries"]
            m = cost.groupby(df["policy"]).mean().sort_values()
            rows.append({"유출 비용": c_esc, "청소 비용": c_clean, "1위": m.index[0], "2위": m.index[1], "3위": m.index[2],
                         "07 파이프라인(P3) 순위": int(list(m.index).index("P3 07 파이프라인")) + 1,
                         "센서 없는 최적 규칙 순위": int(list(m.index).index("규칙 최적 (센서 없음)")) + 1})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "sensitivity_costs.csv", index=False)
    pd.set_option("display.width", 250)
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
