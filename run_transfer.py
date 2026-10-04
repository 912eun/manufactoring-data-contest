"""다른 제품·사출기 로트로 '공정 흔들림 → 불량률' 일반 관계 학습 (1차 관문): python run_transfer.py

데이터: KAMP 원본 unlabeled_data.csv 중 CN7·RG3(650톤-우진2호기)를 뺀 모든 로트 (같은 24개 변수 체계).
설정 (2026-10-04, 결과 보기 전 고정)
  행 제외   : Cycle_Time ≤ 0, 또는 24개 변수 중 절반 이상이 0인 행 (기록 이상)
  표준화    : (사출기, 제품) 안에서 중앙값·MAD robust z. MAD=0이면 그 열은 0으로 둠
  로트      : (사출기, 제품, 계획일, 일련번호). 행 50개 미만 로트 제외
  특징      : 로트를 시간순 50행 창으로 나눠 창마다 [24개 변수 z의 표준편차, |z|>3 행 비율] → 로트 안 평균 (25개)
  정답      : 로트 불량률 = ERR_FACT_QTY ÷ 행 수 (1로 자름)
  모델      : CatBoostRegressor depth 4, 300회, lr 0.05, l2 10, seed 42
  관문      : 제품(품명에서 LH/RH 제거)을 통째로 빼고 학습 → 그 제품 로트 예측.
              제품 안 Spearman ρ(예측, 불량률)의 평균 > 0 이고, 제품 안 불량률 순열(2,000회) p < 0.05면 통과
  시간 교란 점검: 제품 안 ρ(예측, 로트 날짜)도 같이 보고
2차 (관문 통과 시, 2026-10-04 결과 보기 전 고정): python run_transfer.py --apply [--scope provided|all]
  학습    : 관문 대상 로트 중 품명이 CN7·RG3로 시작하는 제품은 모두 뺌 (다른 사출기의 같은 품목 포함)
  적용    : CN7·RG3 샷마다 '현재 샷 포함 직전 50샷' 창(라벨 샷 + 미라벨 샷, 공정값만 사용)의 같은 특징 → 예측 불량률
  표준화  : fold별 unlabeled_cutoffs의 cutoff 이전 미라벨 샷의 중앙값·MAD
  평가    : forward_all 평가 샷 전체 (우리 라벨은 학습에 전혀 쓰지 않음). 기준: 제품별 Recall@10% 순열 p < 0.05
결과: outputs/transfer/{lot_features, gate_by_product}.csv, <eval_dir>/transfer/*.csv
"""
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from scipy.stats import spearmanr

from src.config import EQUIP, FEATS, OUT_DIR, SEED
from src.loading import read_raw

WIN, MIN_ROWS, Z_OUT, N_PERM = 50, 50, 3.0, 2000


def robust_z(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    med = df.groupby(keys)[FEATS].transform("median")
    mad = (df[FEATS] - med).abs().groupby([df[k] for k in keys]).transform("median") * 1.4826
    z = (df[FEATS] - med) / mad.replace(0, np.nan)
    return z.fillna(0.0)


def window_features(z: pd.DataFrame) -> pd.Series:
    """시간순 정렬된 z 행들 → 50행 창별 [변수별 std, 이상 비율]의 평균."""
    n = len(z) // WIN
    blocks = [z.iloc[i * WIN:(i + 1) * WIN] for i in range(n)]
    f = pd.DataFrame([np.r_[b.std().to_numpy(), (b.abs() > Z_OUT).any(axis=1).mean()] for b in blocks],
                     columns=[f"{c}_sd" for c in FEATS] + ["out_frac"])
    return f.mean()


def lot_table() -> pd.DataFrame:
    u = read_raw("unlabeled_data.csv")
    u = u[~((u["EQUIP_NAME"] == EQUIP) & u["PART_NAME"].str[:3].isin(["CN7", "RG3"]))].copy()
    n0 = len(u)
    u = u[(u["Cycle_Time"] > 0) & ((u[FEATS] == 0).sum(axis=1) < len(FEATS) / 2)]
    print(f"다른 제품 행 {n0} → 기록 이상 제외 후 {len(u)}")
    u["ts"] = pd.to_datetime(u["TimeStamp"])
    u["product"] = u["PART_NAME"].str.replace(r"[ ,]*\b(LH|RH)\b.*$", "", regex=True).str.strip()
    z = robust_z(u, ["EQUIP_NAME", "PART_NAME"])
    u = pd.concat([u[["EQUIP_NAME", "PART_NAME", "product", "PART_FACT_PLAN_DATE", "PART_FACT_SERIAL", "ERR_FACT_QTY", "ts"]], z], axis=1)
    rows = []
    for key, g in u.sort_values("ts").groupby(["EQUIP_NAME", "PART_NAME", "PART_FACT_PLAN_DATE", "PART_FACT_SERIAL"]):
        if len(g) < MIN_ROWS:
            continue
        f = window_features(g[FEATS])
        rows.append({"equip": key[0], "part": key[1], "product": g["product"].iloc[0], "plan_date": key[2],
                     "n_rows": len(g), "err": g["ERR_FACT_QTY"].iloc[0], "t_mid": g["ts"].median(), **f})
    lots = pd.DataFrame(rows)
    lots["rate"] = (lots["err"] / lots["n_rows"]).clip(upper=1)
    return lots


def within_rho(df: pd.DataFrame, a: str, b: str) -> pd.Series:
    return df.groupby("product").apply(lambda g: spearmanr(g[a], g[b]).statistic if g[a].nunique() > 1 and g[b].nunique() > 1 else np.nan)


def main() -> None:
    out = OUT_DIR / "transfer"
    out.mkdir(parents=True, exist_ok=True)
    lots = lot_table()
    lots.to_csv(out / "lot_features.csv", index=False)
    X = [c for c in lots.columns if c.endswith("_sd")] + ["out_frac"]
    prods = lots.groupby("product").size()
    keep = prods[prods >= 5].index  # 제품 안 순위상관을 내려면 로트 5개 이상
    lots = lots[lots["product"].isin(keep)].reset_index(drop=True)
    print(f"관문 대상: 제품 {len(keep)}개, 로트 {len(lots)}개 (불량>0 로트 {(lots['err'] > 0).sum()})")
    lots["pred"] = np.nan
    for p in keep:
        tr, te = lots["product"] != p, lots["product"] == p
        m = CatBoostRegressor(depth=4, iterations=300, learning_rate=0.05, l2_leaf_reg=10, random_seed=SEED,
                              verbose=False, thread_count=4, allow_writing_files=False)
        m.fit(lots.loc[tr, X], lots.loc[tr, "rate"])
        lots.loc[te, "pred"] = m.predict(lots.loc[te, X])
    lots["t_num"] = lots["t_mid"].astype("int64")
    by = pd.DataFrame({"n_lots": lots.groupby("product").size(),
                       "rho_rate": within_rho(lots, "pred", "rate"),
                       "rho_time": within_rho(lots, "pred", "t_num"),
                       "rate_time": within_rho(lots, "rate", "t_num")})
    by.to_csv(out / "gate_by_product.csv")
    obs = by["rho_rate"].mean()
    rng = np.random.default_rng(SEED)
    null = np.empty(N_PERM)
    for b in range(N_PERM):
        sh = lots.assign(rate=lots.groupby("product")["rate"].transform(lambda s: rng.permutation(s.to_numpy())))
        null[b] = within_rho(sh, "pred", "rate").mean()
    p = (1 + (null >= obs).sum()) / (1 + N_PERM)
    print(by.round(2).sort_values("n_lots", ascending=False).head(15).to_string())
    print(f"\n제품 안 ρ(예측, 불량률) 평균 = {obs:.3f}, 순열 p = {p:.4f}  → 관문 {'통과' if obs > 0 and p < 0.05 else '불통과'}")
    print(f"제품 안 ρ(예측, 시간) 평균 = {by['rho_time'].mean():.3f},  ρ(불량률, 시간) 평균 = {by['rate_time'].mean():.3f}")


def train_general(lots: pd.DataFrame):
    X = [c for c in lots.columns if c.endswith("_sd")] + ["out_frac"]
    prods = lots.groupby("product").size()
    tr = lots[lots["product"].isin(prods[prods >= 5].index) & ~lots["product"].str[:3].isin(["CN7", "RG3"])]
    m = CatBoostRegressor(depth=4, iterations=300, learning_rate=0.05, l2_leaf_reg=10, random_seed=SEED,
                          verbose=False, thread_count=4, allow_writing_files=False)
    m.fit(tr[X], tr["rate"])
    print(f"일반 모델 학습: 제품 {tr['product'].nunique()}개, 로트 {len(tr)}개")
    return m, X


def make_fit(model, cols, stream: pd.DataFrame, unl: pd.DataFrame, cutoffs: pd.DataFrame):
    """stream: 제품별 라벨+미라벨 샷 공정값(시간순). 라벨(y)은 쓰지 않는다."""
    cut = cutoffs.set_index(["product", "fold"])["unl_cutoff"]

    def fit(X, y, feats, prod=None, fold=None, **_):
        ref = unl[(unl["product"] == prod) & (unl["ts"] <= cut.loc[(prod, fold)])]
        med = ref[FEATS].median()
        mad = ((ref[FEATS] - med).abs().median() * 1.4826).replace(0, np.nan)
        s = stream[stream["product"] == prod].sort_values("ts").reset_index(drop=True)
        z = ((s[FEATS] - med) / mad).fillna(0.0)
        sd = z.rolling(WIN, min_periods=WIN).std()
        out = (z.abs() > Z_OUT).any(axis=1).astype(float).rolling(WIN, min_periods=WIN).mean()
        f = pd.concat([sd.add_suffix("_sd"), out.rename("out_frac")], axis=1)
        pred = pd.Series(model.predict(f[cols].fillna(f[cols].median())), index=s["ts"])
        pred[f[cols].isna().any(axis=1).to_numpy()] = np.nan

        def score(Z):
            v = pred.reindex(Z["ts"]).to_numpy()
            return np.where(np.isnan(v), np.nanmedian(v), v)  # 이력 50샷 미만은 중앙값 (판정보류 대신)
        return score
    return fit


def apply(scope: str) -> None:
    from run_eval import load_shots, run_folds
    from src import metrics as M
    from src.config import eval_dir, split_dir
    lots = pd.read_csv(OUT_DIR / "transfer" / "lot_features.csv")
    model, cols = train_general(lots)
    shots = load_shots(scope)
    unl = pd.read_parquet(OUT_DIR / "data" / "unlabeled_shots.parquet")
    unl = unl[~unl.set_index(["product", "ts"]).index.isin(shots.set_index(["product", "ts"]).index)]
    stream = pd.concat([unl[["product", "ts"] + FEATS], shots[["product", "ts"] + FEATS]], ignore_index=True)
    cut = pd.read_csv(split_dir(scope) / "unlabeled_cutoffs.csv", parse_dates=["t0", "unl_cutoff"])
    models = {"transfer_general": (make_fit(model, cols, stream, unl, cut), False)}
    fold_df, preds, _ = run_folds(shots, unl, models, splits=("forward_all",), scope=scope)
    summary = M.summarize(fold_df, preds, perm_splits=("forward_all",))
    out = eval_dir(scope) / "transfer"
    out.mkdir(parents=True, exist_ok=True)
    preds.to_csv(out / "predictions.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    pd.set_option("display.width", 250)
    c = ["product", "split", "model", "bad_shots", "events", "recall@10%", "recall@10%_CI", "recall@20%",
         "event_recall@10%", "AP_mean", "AUROC_mean", "perm_p@10%", "perm_p@20%"]
    print(summary[c].round(3).to_string(index=False))


if __name__ == "__main__":
    import sys
    if "--apply" in sys.argv:
        apply("all" if "all" in sys.argv else "provided")
    else:
        main()
