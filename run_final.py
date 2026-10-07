"""최종 모델: python run_final.py [--target external|provided]   (먼저 run_preprocess.py, run_splits.py 실행)

제품별 샷 단위 오토인코더(src/autoencoder.py)를 대회 제공 데이터로 학습하고, 저장하고, 예측 파일을 만든다.
설정과 근거: docs/08_autoencoder.md 5절.

모델은 제품마다 역할이 둘이다 (같은 설정이면 한 모델을 같이 쓴다).
- 순위 모델 (검사 순위·실시간 검사): run_autoencoder.py의 보간 선택. CN7 cycle15, RG3 all24, 기준 = 제공 기간 전체.
- 경보 모델 (샷 경고·공정 경보): 보간에서 경보 설정 12개 중 선택. CN7 prev_cycle13·직전 30일, RG3 all24·전체(= 순위 모델).
  CN7 선택은 사전 규칙(양품 경고율 1% 이하)을 결과를 본 뒤 1.5%로 완화한 것이다(docs/08 5절).
- 학습: 대회 제공 기간의 생산 샷(비라벨 + 제공 라벨 기간, 세션 첫 20샷 제외). 라벨 열은 읽지 않는다.
        외삽 기간(10/27~11/06, KAMP 원본에서 가져온 자체 테스트셋)은 학습에 넣지 않는다.
- 예측 대상(--target)
    external (기본): 외삽 기간 샷. 학습 이후 기간이라 운영과 같은 조건이다.
    provided       : 제공 라벨 기간 샷. 학습에 쓴 기간이라 성능 확인용이 아니라 점수 확인용이다.
- 예측 열
    ae_score       순위 모델 재구성 오차 (클수록 평소와 다름). 샷마다 독립
    risk_pct       기준 holdout 샷 중 이 샷보다 점수가 낮은 비율 (0~1, "평소보다 이상한 정도". 불량 확률로 보정한 값은 아니다)
    inspect_now    실시간 검사 대상: 순위 모델의 같은 세션 최근 샷 대비 비율(ae_ratio)이 기준 holdout 비율의 90% 분위를 넘음.
                   샷이 끝나는 즉시 판정한다 (평소 샷의 약 10%가 걸리도록 맞춘 기준). 세션 초반 판정보류 샷은 False
    day_rank, inspect_10/20
                   같은 제품·같은 날 예측 대상 샷 중 점수 순위와 상위 10%/20% 검사 여부. 하루가 끝나야 정해지는 사후 배분용
    alarm_ratio, shot_alarm, process_alarm, alarm_withheld
                   운영 경보: 경보 모델의 같은 세션 최근 샷 대비 비율, 경보선(99.5% 분위) 초과, 최근 10샷 중 3샷 초과,
                   세션 초반 판정보류
- RG3는 공정값으로 불량이 선별되지 않는다(docs/09). RG3 점수는 참고용이고, 무작위 샘플링·캐비티 추적 검사를 함께 권장한다.
결과: outputs/final/{ae_rank_<제품>.pt, ae_alarm_<제품>.pt, predictions_<target>_shots.csv, predictions_<target>_parts.csv,
      final_info.csv}
"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from run_autoencoder import INPUTS
from src import metrics as M
from src.autoencoder import ALARM_Q, ShotAE, adaptive_ratio, process_alarm, reference_shots
from src.config import OUT_DIR, PRODUCTS
from src.features import production_stream, recording_resolution

# (입력, 기준 기간 일수 / None = 제공 기간 전체)
RANK_CONFIG = {"CN7": ("cycle15", None), "RG3": ("all24", None)}         # run_autoencoder 보간 선택 (docs/08 3절)
ALARM_CONFIG = {"CN7": ("prev_cycle13", 30), "RG3": ("all24", None)}     # 경보 설정 보간 선택, CN7은 사후 완화 (docs/08 5절)
BUDGETS = (0.10, 0.20)
NOW_Q = 0.90          # 실시간 검사 기준: 기준 holdout 비율의 분위
OUT = OUT_DIR / "final"


def train(config: tuple, ref: pd.DataFrame) -> tuple[tuple, ShotAE]:
    cols = INPUTS[config[1]]
    return config, ShotAE(ref, cols, recording_resolution(ref, cols))


def ratio_and_thresholds(m: ShotAE, ps: pd.DataFrame, raw: np.ndarray) -> tuple[pd.Series, float, float]:
    """같은 세션 최근 샷 대비 비율과, 기준 holdout 비율로 정한 경보선(99.5%)·실시간 검사 기준(90%)."""
    ratio = adaptive_ratio(ps, raw)
    ho = ratio.loc[m.holdout.index].dropna()
    return ratio, float(np.quantile(ho, ALARM_Q)), float(np.quantile(ho, NOW_Q))


def day_ranks(pred: pd.DataFrame) -> pd.DataFrame:
    """같은 제품·같은 날 예측 대상 샷 안에서 점수 순위와 상위 k% 검사 여부."""
    pred = pred.assign(date=pred["ts"].dt.date)
    pred["day_rank"] = pred.groupby(["product", "date"])["ae_score"].rank(ascending=False, method="first").astype(int)
    n = pred.groupby(["product", "date"])["ae_score"].transform("size")
    for k in BUDGETS:
        pred[f"inspect_{k:.0%}".replace("%", "")] = pred["day_rank"] <= np.ceil(n * k)
    return pred.drop(columns="date")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", choices=("external", "provided"), default="external")
    target = ap.parse_args().target
    OUT.mkdir(parents=True, exist_ok=True)

    stream = production_stream()
    provided = stream[stream["src"] != "external"]
    t_end = provided["ts"].max() + pd.Timedelta(seconds=1)
    configs = sorted({(p, *RANK_CONFIG[p]) for p in PRODUCTS} | {(p, *ALARM_CONFIG[p]) for p in PRODUCTS},
                     key=str)
    refs = {c: reference_shots(provided, c[0], t_end, c[2]) for c in configs}
    with ProcessPoolExecutor(max_workers=len(configs)) as ex:
        models = dict(ex.map(train, configs, [refs[c] for c in configs]))

    meta = pd.read_csv(OUT_DIR / "splits" / ("external_shots.csv" if target == "external" else "shots.csv"),
                       parse_dates=["ts"])
    preds, info = [], []
    for p in PRODUCTS:
        ps = stream[stream["product"] == p]
        sc = ps[["product", "ts"]].copy()
        for role, cfg in (("rank", (p, *RANK_CONFIG[p])), ("alarm", (p, *ALARM_CONFIG[p]))):
            m = models[cfg]
            raw = m(ps)
            ratio, thr_alarm, thr_now = ratio_and_thresholds(m, ps, raw)
            ho = m(m.holdout)
            m.save(OUT / f"ae_{role}_{p}.pt", inputs=cfg[1], period_days=cfg[2], holdout_scores=ho,
                   threshold_alarm=thr_alarm, threshold_now=thr_now)
            if role == "rank":
                sc["ae_score"] = raw
                sc["risk_pct"] = np.searchsorted(np.sort(ho), raw, side="right") / len(ho)
                sc["ae_ratio"] = ratio.to_numpy()
                sc["inspect_now"] = (ratio > thr_now).fillna(False).to_numpy()
            else:
                sc["alarm_ratio"] = ratio.to_numpy()
                sc["alarm_withheld"] = ratio.isna().to_numpy()
                warn = (ratio > thr_alarm).fillna(False)
                sc["shot_alarm"] = warn.to_numpy()
                sc["process_alarm"] = process_alarm(ps, warn).to_numpy()
            info.append(dict(product=p, role=role, inputs=cfg[1], n_inputs=len(m.cols),
                             period=f"{cfg[2]}d" if cfg[2] else "all", ref_shots=len(refs[cfg]),
                             ref_start=refs[cfg]["ts"].min(), ref_end=refs[cfg]["ts"].max(),
                             epochs_mean=np.mean(m.epochs), threshold_alarm=thr_alarm, threshold_now=thr_now))
        preds.append(meta[meta["product"] == p][["product", "ts", "shot_id", "block_id", "y"]]
                     .merge(sc, on=["product", "ts"], how="left", validate="1:1"))
    pred = day_ranks(pd.concat(preds, ignore_index=True))
    assert pred["ae_score"].notna().all(), "예측 대상 샷이 생산 흐름에 없음"

    cols = ["product", "shot_id", "ts", "block_id", "ae_score", "risk_pct", "inspect_now", "day_rank", "inspect_10",
            "inspect_20", "ae_ratio", "alarm_ratio", "shot_alarm", "process_alarm", "alarm_withheld"]
    pred[cols].to_csv(OUT / f"predictions_{target}_shots.csv", index=False, encoding="utf-8-sig")
    rows = pd.read_parquet(OUT_DIR / "data" / f"{'external' if target == 'external' else 'labeled'}_rows.parquet")
    parts = rows[["_id", "product", "ts", "side", "PART_NAME"]].merge(pred[cols], on=["product", "ts"], how="inner")
    parts.to_csv(OUT / f"predictions_{target}_parts.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(info).to_csv(OUT / "final_info.csv", index=False)

    # 최종 확인 (외삽): 이 숫자로 설정을 바꾸지 않는다. 분모 = 라벨 샷 기준(그날 전체 생산량을 모름)
    pd.set_option("display.width", 250)
    print(pd.DataFrame(info).round(4).to_string(index=False))
    print(f"\n예측 {len(pred)}샷 / {len(parts)}부품 → outputs/final/predictions_{target}_*.csv")
    if target == "external":
        chk = pred.rename(columns={"ae_score": "score"}).assign(order_idx=lambda d: d.groupby("product").cumcount(),
                                                                 event_id="")
        for p, g in chk.groupby("product"):
            r = {f"found@{k:.0%}": sum(M.fold_metrics(f)[f"found@{k:.0%}"] for _, f in g.groupby("block_id"))
                 for k in BUDGETS}
            bad = g["y"] == 1
            print(f"[최종 확인] {p}: 불량 {int(bad.sum())}샷 중 10% 검사 {r['found@10%']:.1f}, 20% 검사 {r['found@20%']:.1f}"
                  f" / 실시간 검사 {int(g['inspect_now'].sum())}샷({g['inspect_now'].mean():.1%})에 불량"
                  f" {int((g['inspect_now'] & bad).sum())}샷 / 샷 경고 양품 {g.loc[~bad, 'shot_alarm'].mean():.1%},"
                  f" 불량 {int((g['shot_alarm'] & bad).sum())}샷, 첫 공정 경보 {g.loc[g['process_alarm'], 'ts'].min()}")


if __name__ == "__main__":
    main()
