"""최종 모델: python run_final.py [--target external|provided]   (먼저 run_preprocess.py, run_splits.py 실행)

제품별 샷 단위 오토인코더(src/autoencoder.py)를 대회 제공 데이터 전체로 학습하고, 저장하고, 예측 파일을 만든다.
설정과 근거: docs/08_autoencoder.md (설정은 run_autoencoder.py의 보간 선택 결과를 그대로 쓴다).

- 학습: 대회 제공 기간의 생산 샷 전부(비라벨 + 제공 라벨 기간, 세션 첫 20샷 제외). 라벨 열은 읽지 않는다.
        외삽 기간(10/27~11/06, KAMP 원본에서 가져온 자체 테스트셋)은 학습에 넣지 않는다.
- 입력: CN7 cycle15(온도 9개 제외), RG3 all24(공정값 24개). 하이퍼파라미터는 src/autoencoder.py 고정값.
- 예측 대상(--target)
    external (기본): 외삽 기간 샷. 학습 이후 기간이라 운영과 같은 조건이다.
    provided       : 제공 라벨 기간 샷. 학습에 쓴 기간이라 성능 확인용이 아니라 점수 확인용이다.
- 예측 열
    ae_score       재구성 오차 (클수록 평소와 다름). 샷마다 독립
    risk_pct       기준 holdout 샷 중 이 샷보다 점수가 낮은 비율 (0~1, "평소보다 이상한 정도". 불량 확률로 보정한 값은 아니다)
    day_rank       같은 제품·같은 날 예측 대상 샷 중 점수 순위 (1 = 가장 위험)
    inspect_now    실시간 검사 대상: 같은 세션 최근 샷 대비 비율(ae_ratio)이 기준 holdout 비율의 90% 분위를 넘음.
                   샷이 끝나는 즉시 판정한다 (평소 샷의 약 10%가 걸리도록 맞춘 기준). 세션 초반 판정보류 샷은 False
    inspect_10/20  그날 상위 10%/20% 검사 대상 여부 (분모 = 그날 예측 대상 샷 수). 하루가 끝나야 정해지는 사후 배분용
    ae_ratio, shot_alarm, process_alarm, alarm_withheld
                   운영 경보(보조): 같은 세션 최근 샷 대비 비율, 경보선(99.5% 분위) 초과, 최근 10샷 중 3샷 초과, 세션 초반 판정보류
- RG3는 공정값으로 불량이 선별되지 않는다(docs/08 [한계]). RG3 점수는 참고용이고, 무작위 샘플링·캐비티 추적 검사를 함께 권장한다.
결과: outputs/final/{ae_CN7.pt, ae_RG3.pt, predictions_<target>_shots.csv, predictions_<target>_parts.csv, final_info.csv}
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

FINAL_INPUTS = {"CN7": "cycle15", "RG3": "all24"}   # run_autoencoder 보간 선택 결과 (docs/08 3절)
BUDGETS = (0.10, 0.20)
NOW_Q = 0.90          # 실시간 검사 기준: 기준 holdout 비율의 분위
OUT = OUT_DIR / "final"


def train(prod: str, ref: pd.DataFrame) -> tuple[str, ShotAE]:
    cols = INPUTS[FINAL_INPUTS[prod]]
    return prod, ShotAE(ref, cols, recording_resolution(ref, cols))


def score_stream(model: ShotAE, ps: pd.DataFrame, ho_scores: np.ndarray, thr_ratio: float, thr_now: float) -> pd.DataFrame:
    """품목 생산 흐름 전체를 점수화한다 (적응형 비율은 같은 세션의 앞 샷이 필요해서 흐름 전체에서 계산)."""
    raw = model(ps)
    ratio = adaptive_ratio(ps, raw)
    out = ps[["product", "ts", "src", "session", "pos_in_session"]].assign(
        ae_score=raw, risk_pct=np.searchsorted(np.sort(ho_scores), raw, side="right") / len(ho_scores),
        ae_ratio=ratio.to_numpy(), alarm_withheld=ratio.isna().to_numpy())
    out["inspect_now"] = (out["ae_ratio"] > thr_now).fillna(False)
    out["shot_alarm"] = (out["ae_ratio"] > thr_ratio).fillna(False)
    out["process_alarm"] = process_alarm(ps, out["shot_alarm"]).to_numpy()
    return out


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
    refs = {p: reference_shots(provided, p, t_end, None) for p in PRODUCTS}
    with ProcessPoolExecutor(max_workers=len(PRODUCTS)) as ex:
        models = dict(ex.map(train, PRODUCTS, [refs[p] for p in PRODUCTS]))

    meta = pd.read_csv(OUT_DIR / "splits" / ("external_shots.csv" if target == "external" else "shots.csv"),
                       parse_dates=["ts"])
    preds, info = [], []
    for p in PRODUCTS:
        m, ps = models[p], stream[stream["product"] == p]
        ho = m(m.holdout)
        ratio_ho = adaptive_ratio(ps, m(ps)).loc[m.holdout.index].dropna()
        thr_ratio, thr_now = float(np.quantile(ratio_ho, ALARM_Q)), float(np.quantile(ratio_ho, NOW_Q))
        m.save(OUT / f"ae_{p}.pt", inputs=FINAL_INPUTS[p], holdout_scores=ho, threshold_ratio=thr_ratio,
               threshold_now=thr_now)
        sc = score_stream(m, ps, ho, thr_ratio, thr_now)
        preds.append(meta[meta["product"] == p][["product", "ts", "shot_id", "block_id", "y"]]
                     .merge(sc, on=["product", "ts"], how="left", validate="1:1"))
        info.append(dict(product=p, inputs=FINAL_INPUTS[p], n_inputs=len(m.cols), ref_shots=len(refs[p]),
                         ref_start=refs[p]["ts"].min(), ref_end=refs[p]["ts"].max(), epochs_mean=np.mean(m.epochs),
                         threshold_raw=m.threshold, threshold_ratio=thr_ratio, threshold_now=thr_now))
    pred = day_ranks(pd.concat(preds, ignore_index=True))
    assert pred["ae_score"].notna().all(), "예측 대상 샷이 생산 흐름에 없음"

    cols = ["product", "shot_id", "ts", "block_id", "ae_score", "risk_pct", "inspect_now", "day_rank", "inspect_10",
            "inspect_20", "ae_ratio", "shot_alarm", "process_alarm", "alarm_withheld"]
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
            print(f"[최종 확인] {p}: 불량 {int(g['y'].sum())}샷 중 10% 검사 {r['found@10%']:.1f}, 20% 검사 {r['found@20%']:.1f}"
                  f" / 실시간 검사 {int(g['inspect_now'].sum())}샷({g['inspect_now'].mean():.1%})에서 불량"
                  f" {int((g['inspect_now'] & (g['y'] == 1)).sum())}샷 / 경보 샷 비율 {g['shot_alarm'].mean():.1%},"
                  f" 판정보류 {g['alarm_withheld'].mean():.1%}")


if __name__ == "__main__":
    main()
