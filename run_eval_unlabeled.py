"""설계 B 평가: python run_eval_unlabeled.py [--scope provided|all]   (먼저 run_preprocess.py, run_splits.py, run_eval.py 실행)

비지도 모델(speed_rule, iforest)의 정상 기준을 '라벨 양품 + 평가 블록 이전 미라벨 전체(embargo 적용)'로 학습하고,
forward_all 분할(블록 0 포함 모든 라벨 블록)에서 평가한다. 지도학습 모델은 run_eval.py 결과(forward/block_out/group5)가 보조 평가.
설계는 2026-10-04 사용자 승인.

판정 기준 (결과를 보기 전에 고정):
  CN7: iforest_B가 forward_all Recall@10%에서 speed_rule_B보다 높고 순열 p@10% < 0.05이면 주 후보를 iforest_B로 바꾼다.
       같거나 낮으면 speed_rule_B 유지 (단순한 쪽).
  RG3: 무작위(0.10) 대비 순열 p@10% < 0.05일 때만 '신호 있음'.
주의: 평가 블록과 같은 날 앞쪽 미라벨은 학습에도 생산량 분모에도 들어가므로 생산량 기준 Recall은 낙관적이다. 주 지표는 라벨 샷 기준.
결과: outputs/eval/unlabeled/{predictions, fold_metrics, summary, production_denominator}.csv
"""
import pandas as pd

from run_eval import load_shots, run_folds
from src import metrics as M
from src.config import OUT_DIR, eval_dir, scope_arg, split_dir
from src.models import MODELS, with_unlabeled


def main() -> None:
    scope = scope_arg()
    shots = load_shots(scope)
    unl = pd.read_parquet(OUT_DIR / "data" / "unlabeled_shots.parquet")
    unl = unl[~unl.set_index(["product", "ts"]).index.isin(shots.set_index(["product", "ts"]).index)]
    cut = pd.read_csv(split_dir(scope) / "unlabeled_cutoffs.csv", parse_dates=["t0", "unl_cutoff"])
    models = {f"{n}_B": (with_unlabeled(MODELS[n][0], unl, cut), False) for n in ("speed_rule", "iforest")}
    fold_df, preds, prod_df = run_folds(shots, unl, models, splits=("forward_all",), scope=scope)
    summary = M.summarize(fold_df, preds, perm_splits=("forward_all",))
    out = eval_dir(scope) / "unlabeled"
    out.mkdir(parents=True, exist_ok=True)
    preds.to_csv(out / "predictions.csv", index=False)
    fold_df.to_csv(out / "fold_metrics.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    prod_df.to_csv(out / "production_denominator.csv", index=False)
    pd.set_option("display.width", 250)
    cols = ["product", "split", "model", "bad_shots", "events", "recall@10%", "recall@10%_CI",
            "recall@20%", "recall@50%", "event_recall@10%", "AP_mean", "AUROC_mean", "perm_p@10%", "perm_p@20%"]
    print(summary[[c for c in cols if c in summary]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
