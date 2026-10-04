"""평가 분할 생성 진입점: python run_splits.py [--scope provided|all]

주 결과는 --scope provided(기본, 대회 제공 라벨만) → outputs/splits/. all은 추가 라벨 포함 → outputs/splits_all/.

라벨 샷 표(블록·사건·가동 초기 표시)와 분할(forward / forward_all / block_out / group5)을 outputs/splits/에 만든다.
모든 fold는 assert_no_leak(쌍·이웃·미래 누수 검사)를 통과해야 저장된다. 모델 코드는 이 CSV만 읽는다.
forward_all(설계 B): 비지도 모델 주 평가. 미라벨 학습 한계 시각은 unlabeled_cutoffs.csv.
"""
import numpy as np
import pandas as pd

from src.cleaning import load_labeled_rows
from src.config import EMBARGO, OUT_DIR, scope_arg, split_dir
from src.splits import (assert_no_leak, build_shots, fold_summary, lag_autocorr, make_block_out,
                        make_forward, make_forward_all, make_group5, unlabeled_cutoffs, unlabeled_duplicates)


def main() -> None:
    scope = scope_arg()
    out = split_dir(scope)
    out.mkdir(parents=True, exist_ok=True)
    rows = load_labeled_rows()
    if scope == "provided":
        rows = rows[rows["label_source"] == "provided"].reset_index(drop=True)
    shots = build_shots(rows)
    lag_autocorr(rows, shots).to_csv(out / "lag_autocorr.csv", index=False)

    keep = ["product", "shot_id", "ts", "order_idx", "block_id", "y"]
    unl_all = pd.read_parquet(OUT_DIR / "data" / "unlabeled_shots.parquet")[["product", "ts"]]
    all_splits, all_cut = [], []
    for prod, s in shots.groupby("product"):
        s = s[~s["eval_exclude"]].reset_index(drop=True)  # 초기허용불량 샷: 학습·평가 모두 제외 (order_idx는 유지)
        folds = (make_forward(s, EMBARGO[prod]) + make_forward_all(s, EMBARGO[prod])
                 + make_block_out(s, EMBARGO[prod]) + make_group5(s))
        sp = pd.concat(folds, ignore_index=True)
        sp = sp[sp["role"] != ""]
        unl = unl_all[(unl_all["product"] == prod) & ~unl_all["ts"].isin(s["ts"])]  # 라벨 중복 샷 제거
        cut = unlabeled_cutoffs(sp, unl, EMBARGO[prod]).assign(product=prod)
        assert_no_leak(sp, EMBARGO[prod], cut, unl)
        all_cut.append(cut)
        sp.loc[:, keep + ["split", "fold", "role"]].to_csv(out / f"splits_{prod}.csv", index=False)
        all_splits.append(sp)

    summary = fold_summary(pd.concat(all_splits, ignore_index=True))
    summary.to_csv(out / "fold_summary.csv", index=False)
    shots.to_csv(out / "shots.csv", index=False)
    cuts = pd.concat(all_cut, ignore_index=True)
    cuts.to_csv(out / "unlabeled_cutoffs.csv", index=False)
    dup = unlabeled_duplicates(rows)
    dup.to_csv(out / "unlabeled_exclude.csv", index=False)

    ex = shots[shots["eval_exclude"]]
    print(f"평가 제외(초기허용불량) 샷: {len(ex)}  {ex.groupby('product').size().to_dict()}")
    print(f"shots: {len(shots)}  (불량 샷 {shots['y'].sum()}, 사건 {shots['event_id'].replace('', np.nan).nunique()})")
    print(f"미라벨 중 라벨 샷 중복: {len(dup)}행 → unlabeled_exclude.csv")
    print(summary.to_string(index=False))
    print(cuts.to_string(index=False))


if __name__ == "__main__":
    main()
