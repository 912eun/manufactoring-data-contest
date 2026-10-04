"""GNN 실험: python run_eval_gnn.py [--scope all|provided]   (먼저 run_splits.py, run_eval.py 같은 scope로 실행)

라벨+미라벨 kNN 그래프의 GraphSAGE와 연결 제거 NN을 기존 분할(forward / block_out / group5)에서 비교한다.
설정은 src/gnn.py docstring (결과 보기 전 고정). 2026-10-04 사용자 요청으로 추가 라벨 포함(--scope all)에서 먼저 실행.

채택 기준 (결과를 보기 전에 고정). 제품별로 셋 다 만족:
  1. forward Recall@10%가 연결 제거 NN보다 높고 speed_rule 이상
  2. block_out Recall@10%가 연결 제거 NN보다 낮지 않음
  3. forward 순열 p@10% < 0.05
결과: <eval_dir>/gnn/{predictions, fold_metrics, summary}.csv
"""
import pandas as pd

from run_eval import load_shots, run_folds
from src import metrics as M
from src.config import OUT_DIR, eval_dir, scope_arg, split_dir
from src.gnn import make_fit


def main() -> None:
    scope = scope_arg()
    shots = load_shots(scope)
    unl = pd.read_parquet(OUT_DIR / "data" / "unlabeled_shots.parquet")
    unl = unl[~unl.set_index(["product", "ts"]).index.isin(shots.set_index(["product", "ts"]).index)]
    cut = pd.read_csv(split_dir(scope) / "unlabeled_cutoffs.csv", parse_dates=["t0", "unl_cutoff"])
    models = {"gnn_sage": (make_fit(unl, cut, True), True), "nn_no_edges": (make_fit(unl, cut, False), True)}
    fold_df, preds, _ = run_folds(shots, unl, models, scope=scope)
    summary = M.summarize(fold_df, preds)
    out = eval_dir(scope) / "gnn"
    out.mkdir(parents=True, exist_ok=True)
    preds.to_csv(out / "predictions.csv", index=False)
    fold_df.to_csv(out / "fold_metrics.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    pd.set_option("display.width", 250)
    cols = ["product", "split", "model", "bad_shots", "events", "recall@10%", "recall@10%_CI",
            "recall@20%", "event_recall@10%", "AP_mean", "AUROC_mean", "perm_p@10%"]
    print(summary[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
