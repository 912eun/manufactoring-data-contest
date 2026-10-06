"""모델 점수 → 제조 이상 확률 보정: python run_calibrate.py   (먼저 run_preprocess.py, run_splits.py, run_eval.py)

보정기는 제공 기간 라벨로 학습하고 외삽셋(10/27~11/06)으로 평가한다 (src/calibration.py).
  - AE: 팀원 AE 재구현(world.pipeline_v3.TeamAE)의 세션 적응형 비율. 제공 기간·외삽 모두 같은 고정 AE로 계산(라벨 미사용).
         판정 불가(직전 20샷 미만)는 1.0(중립)으로 둔다. 팀원 AE가 확정되면 그 점수 표로 바꿔 넣으면 된다.
  - 비교: run_eval.py의 지도학습 모델. 보정기 학습에는 제공 기간 block_out 예측(그 샷을 학습에 안 쓴 예측),
          적용에는 external 예측(제공 기간 전체로 학습한 고정 모델)을 쓴다.
결과: outputs/calibration/{metrics.csv, probs_<model>.csv, reliability.csv}
"""
import numpy as np
import pandas as pd

from src.calibration import calibrate, ece, prior_shift
from src.config import FEATS, OUT_DIR

OUT = OUT_DIR / "calibration"


def ae_scores() -> pd.DataFrame:
    from world.pipeline_v3 import CYCLE, TeamAE
    unl = pd.read_parquet(OUT_DIR / "data" / "unlabeled_shots.parquet").assign(period="unl")
    lab = pd.read_parquet(OUT_DIR / "data" / "labeled_shots.parquet").assign(period="fit")
    ext = pd.read_parquet(OUT_DIR / "data" / "external_shots.parquet").assign(period="test")
    s = pd.concat([unl, lab, ext], ignore_index=True).drop_duplicates(["product", "ts"], keep="last")
    s = s[s["setting_ok"]].sort_values(["product", "ts"])
    out = []
    for prod, g in s.groupby("product"):
        ae = TeamAE(prod)
        sess = (g["ts"].diff().dt.total_seconds() / 60 > 30).cumsum().to_numpy()
        r = ae.ratio(ae.score(g[CYCLE].to_numpy(float)), sess)
        out.append(g[["product", "ts", "period", "y"]].assign(score=np.nan_to_num(r, nan=1.0), thr=ae.thr))
    d = pd.concat(out)
    return d[d["period"].isin(["fit", "test"])]


def supervised_scores(model: str) -> pd.DataFrame:
    p = pd.read_csv(OUT_DIR / "eval" / "predictions.csv", parse_dates=["ts"])
    p = p[p["model"] == model]
    fit = p[p["split"] == "block_out"].assign(period="fit")
    test = p[p["split"] == "external"].assign(period="test")
    return pd.concat([fit, test])[["product", "ts", "period", "y", "score"]]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = {"AE (팀원, 재구현)": (ae_scores(), "ratio")}
    for m in ("catboost", "lr", "rf"):
        jobs[m] = (supervised_scores(m), "prob")
    allm, rel = [], []
    for name, (df, kind) in jobs.items():
        probs, met = calibrate(df, kind)
        probs.to_csv(OUT / f"probs_{name.split(' ')[0]}.csv", index=False)
        allm.append(met.assign(model=name))
        for prod, g in probs.groupby("product"):
            _, tab = ece(g["p_platt"].to_numpy(), g["y"].to_numpy())
            rel.append(tab.reset_index().assign(model=name, product=prod))
    m = pd.concat(allm)[["model", "product", "method", "fit_shots", "fit_bad", "test_shots", "test_bad",
                         "rate", "mean_p", "brier", "brier_ref", "brier_skill", "logloss", "ece"]]
    m.to_csv(OUT / "metrics.csv", index=False)
    pd.concat(rel).to_csv(OUT / "reliability.csv", index=False)
    pd.set_option("display.width", 250)
    print("[확률 보정] 제공 기간으로 학습 → 외삽셋 평가 (Brier 기술점수 > 0 이면 '불량률만 예측'보다 나음)")
    print(m.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
