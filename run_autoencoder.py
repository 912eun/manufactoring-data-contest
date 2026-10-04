"""샷 단위 오토인코더 평가: python run_autoencoder.py   (먼저 run_preprocess.py, run_splits.py 실행)

설계와 결과 해석: docs/08_autoencoder.md. 모델: src/autoencoder.py.
1단계 보간: 후보 설정을 모두 학습·평가하고, 보간(제공 기간 라벨) 점수만으로 제품별 설정을 하나 고른다.
2단계 외삽: 고른 설정(과 참고 행)만 외삽 블록을 점수화한다. 최종 확인용이며 이 점수로 아무것도 고르지 않는다.

후보 (실행 전에 고정): 기준 기간 {30d, 60d, all} × 입력 {all24, cycle15, temp9} × 점수 {raw, adaptive} = 18개
  참고 행(후보 아님): ae_prev_cycle13_30d_adaptive = 이전 작업(10/01)의 주 설정. 외삽을 보고 고른 설정이라 후보에서 뺀다.
  cycle15 = 24개 - 온도 9개. prev_cycle13 = cycle15 - Clamp_Open_Position, Average_Screw_RPM.
선택 규칙 (실행 전에 고정): 제품별로 보간 fold의 found@10% 합 → found@20% 합 → AP 평균이 큰 쪽.
  CN7은 forward에 불량이 없어 block_out(10/16 블록, 과거 기준이라 사실상 forward), RG3는 forward로 고른다.
평가
  보간: outputs/splits의 forward/block_out test 샷. 기준 = 그 fold 평가 시작 이전 D일 생산 샷(라벨 미사용).
        group5는 평가 샷이 시간상 흩어져 과거 기준을 정의할 수 없어 뺀다.
  외삽: 제품별 외삽 시작 이전 D일로 한 번 학습한 모델로 외삽 블록을 점수화 (fold = 외삽 블록).
  적응형 점수의 판정보류(세션 시작 약 20샷)는 순위에서 비율 1.0(평소 수준)으로 두고, 그 샷·불량 수를 따로 적는다.
기준선: 무작위(상수 점수), startup_rule(세션 첫 20샷), speed_rule, iforest (speed_rule·iforest는 run_eval과 같은 학습).
결과: outputs/autoencoder/{fold_metrics, summary, selection, ranking, alarms, train_info}.csv, predictions.parquet
  ranking = 보간 후보 순위, selection = 제품별 선택 설정, alarms = 경보선 오탐률·공정 경보(보조 지표)
"""
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from run_eval import KEEP, load_shots, run_external, run_folds
from src import metrics as M
from src.autoencoder import ALARM_Q, ShotAE, adaptive_ratio, process_alarm, reference_shots
from src.config import FEATS, OUT_DIR, PRODUCTS, STARTUP_SHOTS
from src.features import production_stream, recording_resolution
from src.models import MODELS

TEMPS = ["Barrel_Temperature_1", "Barrel_Temperature_2", "Barrel_Temperature_3", "Barrel_Temperature_4",
         "Barrel_Temperature_5", "Barrel_Temperature_6", "Hopper_Temperature", "Mold_Temperature_3",
         "Mold_Temperature_4"]
CYCLE = [f for f in FEATS if f not in TEMPS]
INPUTS = {"all24": FEATS, "cycle15": CYCLE, "temp9": TEMPS,
          "prev_cycle13": [f for f in CYCLE if f not in ("Clamp_Open_Position", "Average_Screw_RPM")]}
PERIODS = {"30d": 30, "60d": 60, "all": None}
SPLITS = ("forward", "block_out")
SELECT_SPLIT = {"CN7": "block_out", "RG3": "forward"}
MIN_REF = 200
OUT = OUT_DIR / "autoencoder"
N_JOBS = max(1, min(7, (os.cpu_count() or 2) - 1))


def configs():
    """(모델 이름, 기간, 입력, 점수 방식, 선택 후보 여부)"""
    for p in PERIODS:
        for i in ("all24", "cycle15", "temp9"):
            for s in ("raw", "adaptive"):
                yield f"ae_{i}_{p}_{s}", p, i, s, True
    yield "ae_prev_cycle13_30d_adaptive", "30d", "prev_cycle13", "adaptive", False


def interp_units(shots):
    """보간 평가 단위 (product, split, fold, test 샷 표, 기준 시점 t0 = 그 fold 평가 시작)."""
    units = []
    idx = shots.set_index("shot_id")
    for prod in PRODUCTS:
        sp = pd.read_csv(OUT_DIR / "splits" / f"splits_{prod}.csv")
        sp = sp[sp["split"].isin(SPLITS) & (sp["role"] == "test")]
        for (split, fold), g in sp.groupby(["split", "fold"], sort=False):
            te = idx.loc[g["shot_id"]].reset_index()
            units.append((prod, split, fold, te, te["ts"].min()))
    return units


def external_units(ext):
    """외삽 평가 단위. 제품별 외삽 시작 이전으로 한 번 학습한 모델을 모든 외삽 블록에 쓴다 (t0 = 외삽 시작)."""
    units = []
    for prod in PRODUCTS:
        e = ext[ext["product"] == prod]
        for blk, te in e.groupby("block_id"):
            units.append((prod, "external", f"ext_b{blk}", te.reset_index(drop=True), e["ts"].min()))
    return units


def _fit_one(prod, t0, pname, iname, ref, ps):
    """AE 하나를 학습하고 그 품목 생산 흐름(ps) 전체를 점수화한다. 경보선은 기준 holdout으로만 정한다."""
    t = time.time()
    info = dict(product=prod, t0=t0, period=pname, inputs=iname, ref_shots=len(ref))
    if len(ref) < MIN_REF:
        return None, dict(info, status="판정보류")
    m = ShotAE(ref, INPUTS[iname], recording_resolution(ref, INPUTS[iname]))
    raw = m(ps)
    ratio = adaptive_ratio(ps, raw)
    thr_ratio = float(np.quantile(ratio.loc[m.holdout.index].dropna(), ALARM_Q))
    sc = pd.DataFrame({"raw": raw, "ratio": ratio.to_numpy()}, index=ps.index)
    for mode, col, thr in (("raw", "raw", m.threshold), ("adaptive", "ratio", thr_ratio)):
        sc[f"exceed_{mode}"] = (sc[col] > thr).fillna(False)
        sc[f"alarm_{mode}"] = process_alarm(ps, sc[f"exceed_{mode}"])
    sc.index = pd.MultiIndex.from_frame(ps[["product", "ts"]])
    return sc, dict(info, ref_start=ref["ts"].min(), ref_end=ref["ts"].max(), epochs_mean=np.mean(m.epochs),
                    thr_raw=m.threshold, thr_ratio=thr_ratio, sec=round(time.time() - t, 1), status="ok")


def fit_all(stream, jobs, n_jobs=N_JOBS):
    """jobs = [(product, t0, 기간, 입력)]. 조합마다 AE를 한 번 학습한다. 학습끼리 독립이라 프로세스로 병렬 실행."""
    tasks = [(prod, t0, pname, iname, reference_shots(stream, prod, t0, PERIODS[pname]),
              stream[stream["product"] == prod]) for prod, t0, pname, iname in sorted(set(jobs))]
    tasks.sort(key=lambda a: -len(a[4]))   # 큰 학습부터 (병렬 효율)
    # joblib(loky)는 임시 폴더 경로에 한글이 있으면 실패해서 표준 라이브러리 프로세스 풀을 쓴다
    with ProcessPoolExecutor(max_workers=n_jobs) as ex:
        futs = [ex.submit(_fit_one, *a) for a in tasks]
        for k, _ in enumerate(as_completed(futs), 1):
            if k % 10 == 0 or k == len(futs):
                print(f"  AE 학습 {k}/{len(futs)}", flush=True)
        out = [f.result() for f in futs]
    cache = {(a[0], a[1], a[2], a[3]): sc for a, (sc, _) in zip(tasks, out) if sc is not None}
    return cache, pd.DataFrame([i for _, i in out])


def ae_predictions(units, cache, stream, allowed=None):
    """allowed = {product: 모델 이름 집합}. 주면 그 모델만 예측 표에 넣는다 (외삽 단계)."""
    pos = stream.set_index(["product", "ts"])["pos_in_session"]
    preds = []
    for prod, split, fold, te, t0 in units:
        key = pd.MultiIndex.from_frame(te[["product", "ts"]])
        base = te[KEEP].assign(split=split, fold=fold, pos_in_session=pos.reindex(key).to_numpy())
        preds.append(base.assign(model="random", score=0.0))
        preds.append(base.assign(model="startup_rule", score=(base["pos_in_session"] < STARTUP_SHOTS).astype(float)))
        for name, pname, iname, smode, _ in configs():
            sc = cache.get((prod, t0, pname, iname))
            if sc is None or (allowed is not None and name not in allowed[prod]):
                continue
            s = sc.reindex(key)
            assert s["raw"].notna().all(), "생산 흐름에 없는 평가 샷"
            score = s["raw"] if smode == "raw" else s["ratio"].fillna(1.0)
            preds.append(base.assign(model=name, score=score.to_numpy(), withheld=s["ratio"].isna().to_numpy(),
                                     exceed=s[f"exceed_{smode}"].to_numpy(), alarm=s[f"alarm_{smode}"].to_numpy()))
    return pd.concat(preds, ignore_index=True)


def baselines(shots, ext):
    """speed_rule·iforest: run_eval과 같은 학습(보간 = 학습 fold 양품, 외삽 = 제공 기간 라벨 전체 양품)."""
    unl = pd.read_parquet(OUT_DIR / "data" / "unlabeled_shots.parquet")
    models = {k: MODELS[k] for k in ("speed_rule", "iforest")}
    _, p1, _ = run_folds(shots, unl, FEATS, models)
    _, p2 = run_external(shots, ext, FEATS, models)
    p = pd.concat([p1[p1["split"].isin(SPLITS)], p2], ignore_index=True)
    return p


def fold_table(preds):
    rows = []
    for (prod, split, fold, model), g in preds.groupby(["product", "split", "fold", "model"], sort=False):
        r = {"product": prod, "split": split, "fold": fold, "model": model, **M.fold_metrics(g)}
        if "withheld" in g and g["withheld"].notna().any():
            w = g["withheld"].fillna(False).astype(bool)
            r["withheld_shots"], r["withheld_bad_shots"] = int(w.sum()), int((w & (g["y"] == 1)).sum())
        rows.append(r)
    return pd.DataFrame(rows)


def select(fold_df, prod):
    """보간 점수만으로 후보 순위를 매긴다. 외삽 fold는 넘겨받지도 않는다."""
    assert not (fold_df["split"] == "external").any(), "선택에 외삽 점수가 섞임"
    cand = [c[0] for c in configs() if c[4]]
    f = fold_df[(fold_df["product"] == prod) & fold_df["model"].isin(cand) & (fold_df["bad_shots"] > 0)
                & (fold_df["split"] == SELECT_SPLIT[prod])]
    agg = f.groupby("model").agg(found10=("found@10%", "sum"), found20=("found@20%", "sum"), AP=("AP", "mean"),
                                 bad_shots=("bad_shots", "sum")).reset_index()
    agg[["found10", "found20", "AP"]] = agg[["found10", "found20", "AP"]].round(6)
    agg = agg.sort_values(["found10", "found20", "AP", "model"], ascending=[False, False, False, True])
    return agg.assign(product=prod, rank=range(1, len(agg) + 1))


def alarm_table(preds):
    rows = []
    p = preds[preds["exceed"].notna()]
    for (prod, split, model), g in p.groupby(["product", "split", "model"], sort=False):
        ex, al, y = g["exceed"].astype(bool), g["alarm"].astype(bool), g["y"] == 1
        rows.append(dict(product=prod, split=split, model=model, good_shots=int((~y).sum()), bad_shots=int(y.sum()),
                         good_exceed_rate=ex[~y].mean(), bad_exceed=int(ex[y].sum()),
                         alarm_rate=al.mean(), withheld_rate=g["withheld"].astype(bool).mean(),
                         first_alarm=g.loc[al, "ts"].min() if al.any() else pd.NaT))
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    shots, ext = load_shots("labeled"), load_shots("external")
    stream = production_stream()
    base = baselines(shots, ext)

    # 1단계 보간: 후보 전부 학습·평가 → 보간 점수만으로 제품별 선택
    units = interp_units(shots)
    jobs = [(u[0], u[4], p, i) for u in units for p in PERIODS for i in INPUTS]
    cache, info = fit_all(stream, jobs)
    preds = pd.concat([ae_predictions(units, cache, stream), base[base["split"] != "external"]], ignore_index=True)
    ranking = pd.concat([select(fold_table(preds), p) for p in PRODUCTS], ignore_index=True)
    ranking.to_csv(OUT / "ranking.csv", index=False)
    chosen = ranking[ranking["rank"] == 1][["product", "model", "found10", "found20", "AP", "bad_shots"]]
    chosen.to_csv(OUT / "selection.csv", index=False)

    # 2단계 외삽 (최종 확인): 고른 설정과 참고 행만
    allowed = {p: {chosen.set_index("product").loc[p, "model"], "ae_prev_cycle13_30d_adaptive"} for p in PRODUCTS}
    cfg = {c[0]: c for c in configs()}
    ext_units = external_units(ext)
    jobs = [(u[0], u[4], cfg[m][1], cfg[m][2]) for u in ext_units for m in allowed[u[0]]]
    cache_ext, info_ext = fit_all(stream, jobs)
    preds = pd.concat([preds, ae_predictions(ext_units, cache_ext, stream, allowed),
                       base[base["split"] == "external"]], ignore_index=True)
    pd.concat([info, info_ext], ignore_index=True).to_csv(OUT / "train_info.csv", index=False)

    preds.to_parquet(OUT / "predictions.parquet", index=False)
    fold_df = fold_table(preds)
    fold_df.to_csv(OUT / "fold_metrics.csv", index=False)
    summary = M.summarize(fold_df, preds, perm_splits=("forward", "block_out", "external"))
    summary.to_csv(OUT / "summary.csv", index=False)
    alarm_table(preds).to_csv(OUT / "alarms.csv", index=False)

    pd.set_option("display.width", 250)
    print("\n[선택: 보간 점수만]\n" + chosen.to_string(index=False))
    show = set(chosen["model"]) | {"ae_prev_cycle13_30d_adaptive", "random", "startup_rule", "speed_rule", "iforest"}
    cols = ["product", "split", "model", "bad_shots", "events", "recall@10%", "recall@10%_CI", "recall@20%",
            "event_recall@10%", "AP_mean", "AUROC_mean", "perm_p@10%"]
    print(summary[summary["model"].isin(show)][cols].round(3).to_string(index=False))
    print("[해석] 선택은 보간 점수로만 했다. external은 최종 확인이며 이미 본 기간이라 독립 검증이 아니다. "
          "보고 형식은 [평가 설정]/[결과]/[한계] (가이드 §4).")


if __name__ == "__main__":
    main()
