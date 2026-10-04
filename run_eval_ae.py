"""팀원 오토인코더(AE) 주 설정 재구현 + 우리 평가 틀로 점검: python run_eval_ae.py [--scope provided|all]

팀원 문서의 주 설정을 그대로 옮겼다 (튜닝 없음). 문서에 없는 세부는 2026-10-04 실행 전에 아래처럼 고정.
  입력      : 사이클 채널 13개 (24개 중 온도 9개·Clamp_Open_Position·Average_Screw_RPM 제외)
  학습 기간 : 제품의 첫 라벨 샷 직전 30일 미라벨 (forward_all 첫 fold의 cutoff까지, embargo 적용). 제품당 모델 1개
  정상 선별 : 규칙 (0값 행·라벨 중복·LH/RH 중복 제거) = 우리 전처리 결과 그대로
  모델      : MLPRegressor 13→16→6→16→13, relu, adam, max_iter 500, seed 42. 학습 샷 기준 표준화
  학습 검증 : 학습 기간의 마지막 20%(시간순)는 적합에서 빼고 임계 산정에만 사용  [문서에 없음 → 고정]
  점수      : 샷 재구성 MSE
  적응형 비율: 점수 ÷ 같은 세션 직전 30샷 점수 중앙값. 직전 샷이 20개 미만이면 판정 불가
              세션 = 라벨+미라벨 샷 흐름에서 30분 넘게 끊기면 새 세션  [문서에 없음 → 블록 정의와 같게 고정]
  샷 경고   : 비율 > 학습 검증 비율의 99.5% 분위수
  공정 경보 : 같은 세션 최근 10샷 중 경고 3샷 이상
비교: iforest_adapt (같은 13변수·같은 학습 기간·같은 적응형 임계로 점수만 Isolation Forest)
평가: forward_all 평가 샷. 순위 지표는 비율(판정 불가는 1)로 Recall@10%·순열 p, 경보 지표는 양품 오경보율·검출 샷(불량 유형별).
주의: 팀원 설정은 이 라벨 기간을 보고 정해졌으므로 결과는 '독립 검증'이 아니라 '재현 확인'이다.
결과: <eval_dir>/ae/{predictions, summary, alarms}.csv
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from run_eval import load_shots, run_folds
from src import metrics as M
from src.cleaning import load_labeled_rows
from src.config import BLOCK_GAP_MIN, FEATS, OUT_DIR, SEED, eval_dir, scope_arg, split_dir

TEMPS = [c for c in FEATS if "Temperature" in c]
CYCLE = [c for c in FEATS if c not in TEMPS + ["Clamp_Open_Position", "Average_Screw_RPM"]]
TRAIN_DAYS, VAL_FRAC, Q, WIN, MIN_HIST = 30, 0.2, 0.995, 30, 20
assert len(CYCLE) == 13


def _fit_scorer(kind: str, X: np.ndarray):
    if kind == "ae":
        m = MLPRegressor(hidden_layer_sizes=(16, 6, 16), activation="relu", solver="adam", max_iter=500,
                         random_state=SEED).fit(X, X)
        return lambda Z: ((m.predict(Z) - Z) ** 2).mean(1)
    m = IsolationForest(n_estimators=200, random_state=SEED).fit(X)
    return lambda Z: -m.score_samples(Z)


def adaptive_ratio(s: pd.DataFrame) -> pd.Series:
    """s: ts, score 열(시간순). 세션별 직전 30샷 중앙값 대비 비율. 직전 20샷 미만이면 NaN."""
    sess = (s["ts"].diff().dt.total_seconds() / 60 > BLOCK_GAP_MIN).cumsum()
    base = s.groupby(sess)["score"].transform(lambda x: x.shift(1).rolling(WIN, min_periods=MIN_HIST).median())
    return s["score"] / base


def alarms(ratio: pd.Series, ts: pd.Series, thr: float) -> pd.Series:
    sess = (ts.diff().dt.total_seconds() / 60 > BLOCK_GAP_MIN).cumsum()
    warn = (ratio > thr).astype(int)
    return warn.groupby(sess).transform(lambda w: w.rolling(10, min_periods=1).sum()) >= 3


def build(kind: str, prod: str, unl: pd.DataFrame, stream: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    tr = unl[(unl["product"] == prod) & (unl["ts"] <= cutoff) & (unl["ts"] > cutoff - pd.Timedelta(days=TRAIN_DAYS))]
    tr = tr.sort_values("ts")
    n_fit = int(len(tr) * (1 - VAL_FRAC))
    sc = StandardScaler().fit(tr[CYCLE].iloc[:n_fit])
    scorer = _fit_scorer(kind, sc.transform(tr[CYCLE].iloc[:n_fit]))
    val = tr.iloc[n_fit:].assign(score=lambda d: scorer(sc.transform(d[CYCLE])))
    thr = float(np.nanquantile(adaptive_ratio(val[["ts", "score"]].reset_index(drop=True)), Q))
    s = stream[(stream["product"] == prod) & (stream["ts"] > cutoff)].sort_values("ts").reset_index(drop=True)
    s["score"] = scorer(sc.transform(s[CYCLE]))
    s["ratio"] = adaptive_ratio(s[["ts", "score"]])
    s["warn"] = s["ratio"] > thr
    s["alarm"] = alarms(s["ratio"], s["ts"], thr)
    print(f"  {kind} {prod}: 학습 {n_fit}샷 / 검증 {len(tr) - n_fit}샷 ({tr['ts'].min():%m-%d}~{tr['ts'].max():%m-%d}), 임계 비율 {thr:.2f}")
    return s.assign(model=f"{kind}_adapt", thr=thr)


def main() -> None:
    scope = scope_arg()
    shots = load_shots(scope)
    unl = pd.read_parquet(OUT_DIR / "data" / "unlabeled_shots.parquet")
    unl = unl[~unl.set_index(["product", "ts"]).index.isin(shots.set_index(["product", "ts"]).index)]
    cut = pd.read_csv(split_dir(scope) / "unlabeled_cutoffs.csv", parse_dates=["t0", "unl_cutoff"])
    stream = pd.concat([unl[["product", "ts"] + FEATS], shots[["product", "ts"] + FEATS]], ignore_index=True)
    built = {}
    for kind in ("ae", "iforest"):
        for prod in ("CN7", "RG3"):
            c = cut[(cut["product"] == prod) & (cut["fold"] == "fa_b0")]["unl_cutoff"].iloc[0]
            built[(kind, prod)] = build(kind, prod, unl, stream, c)

    def make_fit(kind):
        def fit(X, y, feats, prod=None, **_):
            r = built[(kind, prod)].set_index("ts")["ratio"]
            return lambda Z: r.reindex(Z["ts"]).fillna(1.0).to_numpy()  # 판정 불가 = 중립
        return fit

    models = {f"{k}_adapt": (make_fit(k), False) for k in ("ae", "iforest")}
    fold_df, preds, _ = run_folds(shots, unl, models, splits=("forward_all",), scope=scope)
    summary = M.summarize(fold_df, preds, perm_splits=("forward_all",))

    # 경보 지표: forward_all 평가 샷만, 불량 유형별
    reason = (load_labeled_rows().query("y == 1").groupby(["product", "ts"])["Reason"]
              .agg(lambda r: "+".join(sorted(set(r)))).rename("reason"))
    test_ids = pd.concat([pd.read_csv(split_dir(scope) / f"splits_{p}.csv").query("split == 'forward_all' and role == 'test'")
                          for p in ("CN7", "RG3")])["shot_id"]
    te = shots[shots["shot_id"].isin(test_ids)][["product", "ts", "y", "block_id"]].merge(reason, on=["product", "ts"], how="left")
    al = pd.concat(built.values()).merge(te, on=["product", "ts"])
    rows = []
    for (model, prod), g in al.groupby(["model", "product"]):
        good, bad = g[g["y"] == 0], g[g["y"] == 1]
        row = {"model": model, "product": prod, "good_shots": len(good), "undecided_%": 100 * g["ratio"].isna().mean(),
               "good_warn_%": 100 * good["warn"].mean(), "good_alarm_%": 100 * good["alarm"].mean(),
               "bad_shots": len(bad), "bad_warned": int(bad["warn"].sum()), "bad_in_alarm": int(bad["alarm"].sum())}
        for r, b in bad.groupby("reason"):
            row[f"warned[{r}]"] = f"{int(b['warn'].sum())}/{len(b)}"
        rows.append(row)
    alarm_df = pd.DataFrame(rows)
    out = eval_dir(scope) / "ae"
    out.mkdir(parents=True, exist_ok=True)
    preds.to_csv(out / "predictions.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    alarm_df.to_csv(out / "alarms.csv", index=False)
    al.to_csv(out / "alarm_detail.csv", index=False)
    pd.set_option("display.width", 250)
    cols = ["product", "model", "bad_shots", "events", "recall@10%", "recall@10%_CI", "recall@20%",
            "event_recall@10%", "AUROC_mean", "perm_p@10%"]
    print(summary[cols].round(3).to_string(index=False))
    print()
    print(alarm_df.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
