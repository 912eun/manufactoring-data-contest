"""평가 진입점: python run_eval.py [--drop-rpm] [--models 이름,이름]   (먼저 run_preprocess.py, run_splits.py 실행)

outputs/splits/의 분할 파일만 읽어 fold마다 학습·예측하고, src/metrics.py로 요약한다.
- 보간(제공 기간): 분할 3종 fold마다 학습·평가. 모델·피처 선택은 이 점수로만 한다.
- 외삽(10/27~11/06, split="external"): 제공 기간 라벨 전체로 한 번 학습한 고정 모델로 외삽 블록을 점수화.
  최종 확인용이며 이 점수로 아무것도 고르지 않는다. 검사 비율 분모는 "라벨 샷 기준"(그날 전체 생산량 모름).
- 입력: 24개 공정값 (src/config.FEATS). 학습 fold 안에서만 표준화.
  --drop-rpm: Average_Screw_RPM을 뺀 23개로 학습·평가 (결과는 outputs/eval_no_rpm/).
  외삽 기간 일부(CN7 11/03, RG3 전체)는 이 값이 정밀도 손실로 학습 범위 밖이라 24개 입력의 외삽 점수는 왜곡될 수 있다.
- 학습 쪽 불량이 0인 fold의 지도학습 모델은 판정보류로 건너뛴다.
- catboost_joint: 다른 제품의 샷을 학습에 더한다. forward에서는 평가 블록 시작 이전 샷만.
- 지표 부록 ①: 제공 라벨 기간의 평가 블록은 그날 전체 생산 샷(정제된 미라벨 포함) 기준 Recall@k도 계산한다.
- --models: 실험 모델(src/models.VARIANTS)이나 기본 모델을 이름으로 골라 돌린다. 예: --models lightgbm,iforest,lgbm_iforest
  결과는 outputs/eval_variants/<이름_이름>/에 따로 저장하고 판정 분할 표(src/metrics.judge)도 출력한다.
  기본 실행(outputs/eval/)에 넣지 않는 이유는 src/models.py의 VARIANTS 위 주석.
결과: outputs/eval/{predictions, fold_metrics, summary, production_denominator}.csv
"""
import argparse

import numpy as np
import pandas as pd

from src import metrics as M
from src.config import FEATS, OUT_DIR, split_dir
from src.models import MODELS, VARIANTS

BUDGETS = M.BUDGETS


def load_shots(kind: str = "labeled") -> pd.DataFrame:
    """kind: labeled(보간, splits/shots.csv) / external(외삽, splits/external_shots.csv)."""
    meta_file = "shots.csv" if kind == "labeled" else "external_shots.csv"
    meta = pd.read_csv(split_dir() / meta_file, parse_dates=["ts"])
    feats = pd.read_parquet(OUT_DIR / "data" / f"{kind}_shots.parquet")[["product", "ts"] + FEATS]
    shots = meta.merge(feats, on=["product", "ts"], how="left", validate="1:1")
    assert shots[FEATS].notna().all().all(), "분할 샷 표와 전처리 샷 표가 맞지 않음 — 두 스크립트를 다시 실행"
    return shots


KEEP = ["shot_id", "product", "ts", "order_idx", "block_id", "y", "event_id", "startup"]


def run_folds(shots: pd.DataFrame, unl: pd.DataFrame, feats: list[str] = FEATS, models: dict = MODELS,
              splits: tuple = ("forward", "block_out", "group5")):
    fold_rows, preds_all, prod_rows = [], [], []
    idx = shots.set_index("shot_id")
    keep = KEEP
    for prod in ("CN7", "RG3"):
        sp = pd.read_csv(split_dir() / f"splits_{prod}.csv")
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
                    model = fit(trj, trj["y"].to_numpy(), feats, product=trj["product"].to_numpy())
                    score = model(te, te["product"].to_numpy())
                    train_bad = int(trj["y"].sum())
                else:
                    if supervised and tr["y"].sum() == 0:
                        continue  # 판정보류: 학습 불량 0
                    model = fit(tr, tr["y"].to_numpy(), feats, t0=t0, prod=prod, fold=fold)
                    score = model(te)
                    train_bad = int(tr["y"].sum())
                pr = te[keep].assign(split=split, fold=fold, model=name, score=score)
                preds_all.append(pr)
                fold_rows.append({"product": prod, "split": split, "fold": fold, "model": name, "train_bad": train_bad,
                                  **M.fold_metrics(pr)})
                # 지표 부록 ①: 보간 평가 블록은 모두 제공 기간이라 그날 전체 생산 샷 기준으로도 계산
                if split != "group5" and name != "catboost_joint":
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


def run_external(shots: pd.DataFrame, ext: pd.DataFrame, feats: list[str], models: dict = MODELS):
    """외삽 최종 확인: 제공 기간 라벨 전체로 한 번 학습한 고정 모델로 외삽 블록을 점수화한다(fold = 외삽 블록)."""
    fold_rows, preds_all = [], []
    for prod in ("CN7", "RG3"):
        tr, te_all = shots[shots["product"] == prod], ext[ext["product"] == prod]
        for name, (fit, _) in models.items():
            if name == "catboost_joint":
                model = fit(shots, shots["y"].to_numpy(), feats, product=shots["product"].to_numpy())
                score_all = model(te_all, te_all["product"].to_numpy())
                train_bad = int(shots["y"].sum())
            else:
                score_all = fit(tr, tr["y"].to_numpy(), feats)(te_all)
                train_bad = int(tr["y"].sum())
            pr_all = te_all[KEEP].assign(split="external", model=name, score=score_all)
            for blk, pr in pr_all.groupby("block_id"):
                pr = pr.assign(fold=f"ext_b{blk}")
                preds_all.append(pr)
                fold_rows.append({"product": prod, "split": "external", "fold": f"ext_b{blk}", "model": name,
                                  "train_bad": train_bad, **M.fold_metrics(pr)})
    return pd.DataFrame(fold_rows), pd.concat(preds_all, ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--drop-rpm", action="store_true", help="Average_Screw_RPM을 입력에서 뺀다")
    ap.add_argument("--models", help="쉼표로 구분한 모델 이름. 결과는 outputs/eval_variants/에 따로 저장. "
                                     f"실험 모델: {', '.join(VARIANTS)} / 기본 모델: {', '.join(MODELS)}")
    args = ap.parse_args()
    drop_rpm = args.drop_rpm
    feats = [f for f in FEATS if not (drop_rpm and f == "Average_Screw_RPM")]
    models = MODELS
    if args.models:
        names = [n.strip() for n in args.models.split(",") if n.strip()]
        registry = {**MODELS, **VARIANTS}
        unknown = [n for n in names if n not in registry]
        if unknown:
            ap.error(f"모르는 모델: {unknown}. 가능: {list(registry)}")
        models = {n: registry[n] for n in names}

    shots, ext = load_shots("labeled"), load_shots("external")
    unl = pd.read_parquet(OUT_DIR / "data" / "unlabeled_shots.parquet")
    fold_df, preds, prod_df = run_folds(shots, unl, feats, models)
    ext_fold, ext_preds = run_external(shots, ext, feats, models)
    fold_df = pd.concat([fold_df, ext_fold], ignore_index=True)
    preds = pd.concat([preds, ext_preds], ignore_index=True)
    summary = M.summarize(fold_df, preds, perm_splits=("forward", "block_out", "external"))
    if args.models:
        out = OUT_DIR / "eval_variants" / ("_".join(models) + ("_no_rpm" if drop_rpm else ""))
    else:
        out = OUT_DIR / ("eval_no_rpm" if drop_rpm else "eval")
    out.mkdir(parents=True, exist_ok=True)
    preds.to_csv(out / "predictions.csv", index=False)
    fold_df.to_csv(out / "fold_metrics.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    prod_df.to_csv(out / "production_denominator.csv", index=False)

    pd.set_option("display.width", 250)
    cols = ["product", "split", "model", "bad_shots", "events", "recall@10%", "recall@10%_CI",
            "recall@20%", "event_recall@10%", "AP_mean", "AUROC_mean", "perm_p@10%"]
    print(summary[cols].round(3).to_string(index=False))
    print(f"\n입력 {len(feats)}개" + (" (Average_Screw_RPM 제외)" if drop_rpm else ""))
    print("[해석] forward가 주 평가. group5 ≫ forward/block_out이면 시기 누수 신호 (가이드 §2). "
          "external은 외삽 최종 확인용으로 모델 선택에 쓰지 않는다. 보고 형식은 [평가 설정]/[결과]/[한계] (가이드 §4).")
    if args.models:
        print("\n[판정 분할] CN7 block_out, RG3 forward, Recall@10% 순열 p < 0.05 (결과 보기 전 고정)")
        print(M.judge(summary).round(3).to_string(index=False))
        fb = fold_df[(fold_df["model"] == "lgbm_iforest") & (fold_df["train_bad"] == 0)]
        if len(fb):
            print("\n[lgbm_iforest] 학습 불량 0건이라 IF 단독으로 대체된 fold:",
                  ", ".join(f"{r.product} {r.split} {r.fold}" for r in fb.itertuples()))
    print(f"\n결과 저장: {out}")


if __name__ == "__main__":
    main()
