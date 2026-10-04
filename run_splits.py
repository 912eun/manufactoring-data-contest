"""평가 분할 생성 진입점: python run_splits.py

보간(제공 기간) 라벨 샷 표(블록·사건·가동 초기 표시)와 분할 3종(forward / block_out / group5)을 outputs/splits/에 만든다.
외삽셋(10/27~11/06) 샷 표는 external_shots.csv로 따로 저장한다. 외삽셋은 분할에 넣지 않는다(최종 확인용).
모든 fold는 assert_no_leak(쌍·이웃·미래 누수 검사)를 통과해야 저장된다. 모델 코드는 이 CSV만 읽는다.
"""
import numpy as np
import pandas as pd

from src.cleaning import load_external_rows, load_labeled_rows
from src.config import EMBARGO, OUT_DIR
from src.splits import (assert_no_leak, build_shots, fold_summary, lag_autocorr, make_block_out,
                        make_forward, make_group5, unlabeled_duplicates)


def main() -> None:
    out = OUT_DIR / "splits"
    out.mkdir(parents=True, exist_ok=True)
    rows = load_labeled_rows()
    shots = build_shots(rows)
    lag_autocorr(rows, shots).to_csv(out / "lag_autocorr.csv", index=False)

    keep = ["product", "shot_id", "ts", "order_idx", "block_id", "y"]
    all_splits = []
    for prod, s in shots.groupby("product"):
        s = s.reset_index(drop=True)
        folds = make_forward(s, EMBARGO[prod]) + make_block_out(s, EMBARGO[prod]) + make_group5(s)
        sp = pd.concat(folds, ignore_index=True)
        sp = sp[sp["role"] != ""]
        assert_no_leak(sp, EMBARGO[prod])
        sp.loc[:, keep + ["split", "fold", "role"]].to_csv(out / f"splits_{prod}.csv", index=False)
        all_splits.append(sp)

    summary = fold_summary(pd.concat(all_splits, ignore_index=True))
    summary.to_csv(out / "fold_summary.csv", index=False)
    shots.to_csv(out / "shots.csv", index=False)
    ext = build_shots(load_external_rows(), interval="extrapolation")
    ext.to_csv(out / "external_shots.csv", index=False)
    dup = unlabeled_duplicates(rows)
    dup.to_csv(out / "unlabeled_exclude.csv", index=False)

    print(f"shots: {len(shots)}  (불량 샷 {shots['y'].sum()}, 사건 {shots['event_id'].replace('', np.nan).nunique()})")
    print(f"외삽 shots: {len(ext)}  (불량 샷 {ext['y'].sum()}, 사건 {ext['event_id'].replace('', np.nan).nunique()}) "
          "→ external_shots.csv")
    print(f"미라벨 중 라벨 샷 중복: {len(dup)}행 → unlabeled_exclude.csv")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
