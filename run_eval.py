"""평가 진입점: python run_eval.py [--scope provided|all]   (먼저 run_preprocess.py, run_splits.py 같은 scope로 실행)

outputs/splits/의 분할 파일만 읽어 fold마다 학습·예측하고, src/metrics.py로 요약한다.
- 입력: 24개 공정값 (src/config.FEATS). 학습 fold 안에서만 표준화.
- 학습 쪽 불량이 0인 fold의 지도학습 모델은 판정보류로 건너뛴다.
- catboost_joint: 다른 제품의 샷을 학습에 더한다. forward에서는 평가 블록 시작 이전 샷만.
- 지표 부록 ①: 제공 라벨 기간의 평가 블록은 그날 전체 생산 샷(정제된 미라벨 포함) 기준 Recall@k도 계산한다.
결과: outputs/eval/{predictions, fold_metrics, summary, production_denominator}.csv
"""
import numpy as np
import pandas as pd

from src import metrics as M
from src.config import FEATS, OUT_DIR, eval_dir, scope_arg, split_dir
from src.models import MODELS

BUDGETS = M.BUDGETS


def load_shots(scope: str = "provided") -> pd.DataFrame:
    meta = pd.read_csv(split_dir(scope) / "shots.csv", parse_dates=["ts"])
    feats = pd.read_parquet(OUT_DIR / "data" / "labeled_shots.parquet")[["product", "ts"] + FEATS]
    shots = meta.merge(feats, on=["product", "ts"], how="left", validate="1:1")
    assert shots[FEATS].notna().all().all(), "분할 샷 표와 전처리 샷 표가 맞지 않음 — 두 스크립트를 다시 실행"
    return shots


def run_folds(shots: pd.DataFrame, unl: pd.DataFrame, models: dict = MODELS,
              splits: tuple = ("forward", "block_out", "group5"), scope: str = "provided"):
    fold_rows, preds_all, prod_rows = [], [], []
    idx = shots.set_index("shot_id")
    keep = ["shot_id", "product", "ts", "order_idx", "block_id", "y", "event_id", "startup", "label_source"]
    for prod in ("CN7", "RG3"):
        sp = pd.read_csv(split_dir(scope) / f"splits_{prod}.csv")
        sp = sp[sp["split"].isin(splits)]
        for (split, fold), g in sp.groupby(["split", "fold"], sort=False):
            tr = idx.loc[g.loc[g["role"] == "train", "shot_id"]].reset_index()
            te = idx.loc[g.loc[g["role"] == "test", "shot_id"]].reset_index()
            t0 = te["ts"].min()
            for name, (fit, supervised) in models.items():
                if name == "catboost_joint":
                    other = shots[shots["product"] != prod]
                    if split == "forward":
                        other = other[other["ts"] < t0]
                    trj = pd.concat([tr, other], ignore_index=True)
                    if supervised and trj["y"].sum() == 0:
                        continue
                    model = fit(trj, trj["y"].to_numpy(), FEATS, product=trj["product"].to_numpy())
                    score = model(te, te["product"].to_numpy())
                else:
                    if supervised and tr["y"].sum() == 0:
                        continue  # 판정보류: 학습 불량 0
                    model = fit(tr, tr["y"].to_numpy(), FEATS, t0=t0, prod=prod, fold=fold)
                    score = model(te)
                pr = te[keep].assign(split=split, fold=fold, model=name, score=score)
                preds_all.append(pr)
                fold_rows.append({"product": prod, "split": split, "fold": fold, "model": name, **M.fold_metrics(pr)})
                # 지표 부록 ①: 제공 라벨 기간이면 그날 전체 생산 샷 기준으로도 계산
                if (te["label_source"] == "provided").all() and split != "group5" and name != "catboost_joint":
                    days = te["ts"].dt.date.unique()
                    # 그날 생산 = 정제된 미라벨 샷 + 같은 날 다른 블록의 라벨 샷 (미라벨 파일에서는 라벨 중복으로 빠져 있음)
                    same_day = lambda d: d[(d["product"] == prod) & d["ts"].dt.date.isin(days) & ~d["ts"].isin(te["ts"])]
                    pop = pd.concat([same_day(unl), same_day(shots)], ignore_index=True).drop_duplicates("ts")
                    allscore = np.concatenate([score, model(pop)])
                    ally = np.concatenate([te["y"].to_numpy(), np.zeros(len(pop))])
                    row = {"product": prod, "split": split, "fold": fold, "model": name,
                           "labeled_shots": len(te), "production_shots": len(allscore), "bad_shots": int(te["y"].sum())}
                    for k in BUDGETS:
                        row[f"found@{k:.0%}_production"] = float((M.inclusion_prob(allscore, k) * ally).sum())
                    prod_rows.append(row)
    return pd.DataFrame(fold_rows), pd.concat(preds_all, ignore_index=True), pd.DataFrame(prod_rows)


def main() -> None:
    scope = scope_arg()
    shots = load_shots(scope)
    unl = pd.read_parquet(OUT_DIR / "data" / "unlabeled_shots.parquet")
    fold_df, preds, prod_df = run_folds(shots, unl, scope=scope)
    summary = M.summarize(fold_df, preds)
    out = eval_dir(scope)
    out.mkdir(parents=True, exist_ok=True)
    preds.to_csv(out / "predictions.csv", index=False)
    fold_df.to_csv(out / "fold_metrics.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    prod_df.to_csv(out / "production_denominator.csv", index=False)

    pd.set_option("display.width", 250)
    cols = ["product", "split", "model", "bad_shots", "events", "recall@10%", "recall@10%_CI",
            "recall@20%", "event_recall@10%", "AP_mean", "AUROC_mean", "perm_p@10%"]
    print(summary[cols].round(3).to_string(index=False))
    print("\n[해석] forward가 주 평가. group5 ≫ forward/block_out이면 시기 누수 신호 (가이드 §2). "
          "보고 형식은 [평가 설정]/[결과]/[한계] (가이드 §4).")


if __name__ == "__main__":
    main()
