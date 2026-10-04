"""시기 불변 변수 실험 (A) + 점수의 시기 예측력 진단 (B): python run_eval_invariant.py [--scope provided|all]

forward_all에서 iforest_B(24개 변수)와 iforest_B_inv(학습 데이터에서 블록 간 분산 비율 η² < 0.5인 변수만)를 비교한다.
η²는 fold마다 학습 데이터의 정상 샷(라벨 양품 + cutoff 이전 미라벨)으로만 계산하며 라벨은 쓰지 않는다.
진단 B: 학습 데이터 정상 샷 점수의 η² (클수록 점수가 '어느 블록인지'를 표시).

채택 기준 (2026-10-04, 결과 보기 전 고정). 제품별로 셋 다 만족:
  1. forward_all Recall@10%가 iforest_B 이상
  2. 점수 η²(fold 중앙값)가 iforest_B보다 낮음
  3. 순열 p@10% < 0.05
결과: <eval_dir>/invariant/{predictions, fold_metrics, summary, fold_log}.csv
"""
import pandas as pd

from run_eval import load_shots, run_folds
from src import metrics as M
from src.config import BLOCK_GAP_MIN, FEATS, OUT_DIR, eval_dir, scope_arg, split_dir
from src.models import fit_iforest, with_invariant, with_period_log, with_unlabeled

THRESHOLD = 0.5


def main() -> None:
    scope = scope_arg()
    shots = load_shots(scope)
    unl = pd.read_parquet(OUT_DIR / "data" / "unlabeled_shots.parquet")
    unl = unl[~unl.set_index(["product", "ts"]).index.isin(shots.set_index(["product", "ts"]).index)]
    cut = pd.read_csv(split_dir(scope) / "unlabeled_cutoffs.csv", parse_dates=["t0", "unl_cutoff"])
    log_base, log_inv = [], []
    models = {
        "iforest_B": (with_unlabeled(with_period_log(fit_iforest, BLOCK_GAP_MIN, log_base), unl, cut), False),
        "iforest_B_inv": (with_unlabeled(with_invariant(fit_iforest, THRESHOLD, BLOCK_GAP_MIN, log_inv), unl, cut), False),
    }
    fold_df, preds, _ = run_folds(shots, unl, models, splits=("forward_all",), scope=scope)
    summary = M.summarize(fold_df, preds, perm_splits=("forward_all",))
    lb = pd.DataFrame(log_base).assign(model="iforest_B")
    li = pd.DataFrame(log_inv).assign(model="iforest_B_inv")
    eta = pd.DataFrame([r["eta"] for r in log_inv])
    li["n_keep"] = li["keep"].map(len)
    li["keep"] = li["keep"].map(lambda k: ";".join(k))
    fold_log = pd.concat([lb, li.drop(columns="eta")], ignore_index=True)
    out = eval_dir(scope) / "invariant"
    out.mkdir(parents=True, exist_ok=True)
    preds.to_csv(out / "predictions.csv", index=False)
    fold_df.to_csv(out / "fold_metrics.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    fold_log.to_csv(out / "fold_log.csv", index=False)
    pd.concat([li[["product", "fold"]], eta], axis=1).to_csv(out / "variable_eta2.csv", index=False)

    pd.set_option("display.width", 250)
    cols = ["product", "split", "model", "bad_shots", "events", "recall@10%", "recall@10%_CI", "recall@20%",
            "event_recall@10%", "AP_mean", "AUROC_mean", "perm_p@10%", "perm_p@20%"]
    print(summary[cols].round(3).to_string(index=False))
    print("\n[진단 B] 학습 정상 샷 점수의 η² (fold 중앙값)")
    print(fold_log.groupby(["product", "model"])["score_eta2"].median().round(3).to_string())
    print("\n[유지 변수 수] fold별:", li.groupby("product")["n_keep"].agg(["min", "max"]).to_dict("index"))
    print("\n[변수 η² 중앙값] (≥0.5 제외)")
    print(pd.concat([li[["product"]], eta], axis=1).groupby("product").median().T.round(2).sort_values("CN7").to_string())


if __name__ == "__main__":
    main()
