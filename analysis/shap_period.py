# 이전 분석 (2026-10-04): CatBoost SHAP 시기 변수 비중. 최종 모델 해석은 run_shap.py(팀 develop). 실행: python -m analysis.shap_period
"""SHAP 진단: python run_shap.py   (먼저 run_splits.py, run_eval_invariant.py 실행. 제공 라벨 기준)

모델이 '시기'를 보는지 '불량 원리'를 보는지 확인한다. 성능 지표가 아니라 진단이다.
  1. iforest_B (비지도, forward_all 첫 불량 블록 fold): 평가 블록 안에서 불량 샷과 양품 샷의 SHAP 차이
     → 같은 블록 안 비교라 블록 수준 차이는 상쇄된다. 불량 샷을 '더 이상하게' 만든 변수.
  2. CatBoost (지도, 제공 라벨 전체로 학습한 in-sample): 평균 |SHAP| 상위 변수
     → 학습 데이터 설명이므로 일반화 근거가 아니다. 상위 변수가 시기 변수(η² 높음)인지 표시.
변수 옆 η²는 run_eval_invariant.py의 variable_eta2.csv 중앙값(학습 데이터 정상 샷, 블록 간 분산 비율).
결과: outputs/eval/shap/{iforest_within_block, catboost_global}.csv
"""
import numpy as np
import pandas as pd
import shap
from catboost import Pool
from sklearn.ensemble import IsolationForest

from run_eval import load_shots
from src.config import FEATS, OUT_DIR, SEED, eval_dir, split_dir
from src.models import Prep


def main() -> None:
    shots = load_shots()
    unl = pd.read_parquet(OUT_DIR / "data" / "unlabeled_shots.parquet")
    unl = unl[~unl.set_index(["product", "ts"]).index.isin(shots.set_index(["product", "ts"]).index)]
    cut = pd.read_csv(split_dir() / "unlabeled_cutoffs.csv", parse_dates=["t0", "unl_cutoff"])
    eta = pd.read_csv(eval_dir() / "invariant" / "variable_eta2.csv").groupby("product")[FEATS].median()
    out = eval_dir() / "shap"
    out.mkdir(parents=True, exist_ok=True)
    rows_if, rows_cb = [], []
    for prod in ("CN7", "RG3"):
        sp = pd.read_csv(split_dir() / f"splits_{prod}.csv")
        fa = sp[(sp["split"] == "forward_all")]
        # 1. 불량이 있는 forward_all fold 각각에서 iforest_B와 같은 학습 데이터로 다시 적합 (run_eval_unlabeled와 동일 설정)
        for fold, g in fa.groupby("fold"):
            te = shots[shots["shot_id"].isin(g.loc[g["role"] == "test", "shot_id"])]
            if te["y"].sum() == 0:
                continue
            tr = shots[shots["shot_id"].isin(g.loc[g["role"] == "train", "shot_id"])]
            c = cut[(cut["product"] == prod) & (cut["fold"] == fold)]["unl_cutoff"].iloc[0]
            u = unl[(unl["product"] == prod) & (unl["ts"] <= c)]
            Xn = pd.concat([tr.loc[tr["y"] == 0, FEATS], u[FEATS]], ignore_index=True)
            p = Prep(Xn, FEATS)
            m = IsolationForest(n_estimators=200, random_state=SEED).fit(p(Xn))
            sv = -shap.TreeExplainer(m).shap_values(p(te))  # 부호 반전: 클수록 이상(위험)
            sv = pd.DataFrame(sv, columns=p.cols)
            diff = sv[te["y"].to_numpy() == 1].mean() - sv[te["y"].to_numpy() == 0].mean()
            for col, d in diff.items():
                rows_if.append({"product": prod, "fold": fold, "bad_shots": int(te["y"].sum()),
                                "feature": col, "shap_bad_minus_good": d, "eta2": eta.loc[prod, col]})
        # 2. CatBoost in-sample 전역 중요도 (제공 라벨 전체)
        from catboost import CatBoostClassifier
        d = shots[shots["product"] == prod]
        cb = CatBoostClassifier(depth=4, iterations=300, learning_rate=0.05, l2_leaf_reg=10, boosting_type="Ordered",
                                random_seed=SEED, verbose=False, thread_count=4, allow_writing_files=False)
        cb.fit(d[FEATS], d["y"])
        sv = cb.get_feature_importance(Pool(d[FEATS], d["y"]), type="ShapValues")[:, :-1]
        imp = np.abs(sv).mean(0)
        for col, v in zip(FEATS, imp):
            rows_cb.append({"product": prod, "feature": col, "mean_abs_shap": v, "eta2": eta.loc[prod, col]})
    a = pd.DataFrame(rows_if)
    b = pd.DataFrame(rows_cb)
    a.to_csv(out / "iforest_within_block.csv", index=False)
    b.to_csv(out / "catboost_global.csv", index=False)
    pd.set_option("display.width", 200)
    for prod in ("CN7", "RG3"):
        x = a[a["product"] == prod].groupby("feature").agg(shap_bad_minus_good=("shap_bad_minus_good", "mean"),
                                                          eta2=("eta2", "first"))
        print(f"\n[{prod}] iforest_B: 같은 블록 안 불량-양품 SHAP 차이 상위 (fold {a.loc[a['product'] == prod, 'fold'].unique().tolist()})")
        print(x.sort_values("shap_bad_minus_good", ascending=False).head(6).round(3).to_string())
        y = b[b["product"] == prod].set_index("feature").sort_values("mean_abs_shap", ascending=False)
        share = y["mean_abs_shap"] / y["mean_abs_shap"].sum()
        print(f"[{prod}] CatBoost in-sample 평균 |SHAP| 상위 / 시기 변수(η²≥0.5) 비중 {share[y['eta2'] >= 0.5].sum():.0%}")
        print(y.assign(share=share).head(6)[["share", "eta2"]].round(3).to_string())


if __name__ == "__main__":
    main()
