"""최종 모델: python run_final.py [--target external|provided]   (먼저 run_preprocess.py, run_splits.py 실행)

제품별 샷 단위 오토인코더(src/autoencoder.py)로 ① 불량률 대응표를 만들고 ② 대회 제공 데이터로 최종 모델을 학습·저장하고
③ 예측 파일을 만든다. 설정과 근거: docs/08_autoencoder.md 5절.

모델은 제품마다 역할이 둘이다 (같은 설정이면 한 모델을 같이 쓴다).
- 순위 모델 (검사 순위·실시간 검사·불량률): run_autoencoder.py의 보간 선택. CN7 cycle15, RG3 all24, 기준 = 제공 기간 전체.
- 경보 모델 (샷 경고·공정 경보): 보간에서 경보 설정 12개 중 선택. CN7 prev_cycle13·직전 30일, RG3 all24·전체(= 순위 모델).
  CN7 선택은 사전 규칙(양품 경고율 1% 이하)을 결과를 본 뒤 1.5%로 완화한 것이다.

단계
- 입력 검문: 세팅 불일치 샷(클램프 열림 위치가 계획 품목의 세팅이 아님, setting_ok=False)은 점수를 매기지 않고 생산 흐름·
  검사 분모에서 뺀다 (src/gate.py와 같은 규칙, docs/01 2장). 예측 파일에는 gate 열로 표시한다.
- 불량률 대응표: 제공 기간 라벨 샷을 그 블록 시작 이전 데이터로만 학습한 순위 모델로 점수화하고(과거만), 같은 세션 기준 비율이
  기준 holdout 분포의 어느 위치인지(ratio_pct)로 구간을 나눠 구간별 불량률과 Wilson 95% 신뢰구간을 구한다.
  구간 순서와 불량률 순서가 어긋나면 인접 구간을 합친다(단조 병합, pool-adjacent-violators). 결과를 본 뒤 추가한 처리다.
  라벨 구간은 불량이 몰린 구간이라 실제 생산 불량률보다 높게 나온다 (EVALUATION_METRICS §3 ④).
- 학습: 대회 제공 기간의 생산 샷(비라벨 + 제공 라벨 기간, 세션 첫 20샷 제외). 라벨 열은 읽지 않는다.
        외삽 기간(10/27~11/06, KAMP 원본에서 가져온 자체 테스트셋)은 학습에 넣지 않는다.
- 예측 대상(--target)
    external (기본): 외삽 기간 샷. 학습 이후 기간이라 운영과 같은 조건이다.
    provided       : 제공 라벨 기간 샷. 학습에 쓴 기간이라 성능 확인용이 아니라 점수 확인용이다.

예측 열
    gate           "score" 또는 "skip:setting_mismatch" (skip이면 아래 점수 열은 비어 있다)
    ae_score       순위 모델 재구성 오차 (클수록 평소와 다름). 샷마다 독립
    risk_pct       기준 holdout 샷 중 이 샷보다 점수가 낮은 비율 (0~1)
    ratio_pct      같은 세션 최근 샷 대비 비율(ae_ratio)이 기준 holdout 비율 분포에서 차지하는 위치 (0~1). 세션 초반은 비어 있음
    risk_band      불량률 대응표 구간: >=99.5% / 95~99.5% / 90~95% / <90% / 판정보류
    defect_rate, defect_rate_lo, defect_rate_hi
                   그 구간(단조 병합 후)의 라벨 구간 기준 불량률과 95% 신뢰구간 (과거만 학습한 모델 기준, 제품별).
                   불량 "확률" 해석의 근거. 대응표에 근거가 없는 구간(예: CN7 판정보류)은 비어 있다
    inspect_now    실시간 검사 대상: ratio_pct >= 0.90. 샷이 끝나는 즉시 판정한다. 세션 초반(비율 판정보류)은 False
    startup_window 세션 시작 후 20샷 안 (가동 초기 확인 규칙). 점수가 아니라 운영 규칙이며, 세션 초반은 inspect_now가
                   판정하지 못하므로 따로 표시한다 (외삽 결과를 본 뒤 추가: raw 점수 대체 판정은 RPM 기록 형식 변경 때문에 쓰지 않음)
    day_rank, inspect_10/20
                   같은 제품·같은 날 점수 순위와 상위 10%/20% 검사 여부 (검문 통과 샷만 분모). 하루가 끝나야 정해지는 사후 배분용
    alarm_ratio, shot_alarm, process_alarm, alarm_withheld
                   운영 경보: 경보 모델의 같은 세션 최근 샷 대비 비율, 경보선(99.5% 분위) 초과, 최근 10샷 중 3샷 초과,
                   세션 초반 판정보류
- RG3는 공정값으로 불량이 선별되지 않는다(docs/09). RG3 점수·불량률은 참고용이고, 무작위 샘플링·캐비티 추적 검사를 권장한다.
결과: outputs/final/{ae_rank_<제품>.pt, ae_alarm_<제품>.pt, calibration.csv, predictions_<target>_shots.csv,
      predictions_<target>_parts.csv, final_info.csv}
"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from run_autoencoder import INPUTS
from run_eval import load_shots
from src import metrics as M
from src.autoencoder import (ALARM_Q, ShotAE, adaptive_ratio, process_alarm, production_stream,
                             recording_resolution, reference_shots)
from src.config import OUT_DIR, PRODUCTS, STARTUP_SHOTS

# (입력, 기준 기간 일수 / None = 기준 시점 이전 전체)
RANK_CONFIG = {"CN7": ("cycle15", None), "RG3": ("all24", None)}         # run_autoencoder 보간 선택 (docs/08 3절)
ALARM_CONFIG = {"CN7": ("prev_cycle13", 30), "RG3": ("all24", None)}     # 경보 설정 보간 선택, CN7은 사후 완화 (docs/08 5절)
BUDGETS = (0.10, 0.20)
NOW_Q = 0.90          # 실시간 검사 기준 (ratio_pct)
BANDS = [(0.995, ">=99.5%"), (0.95, "95~99.5%"), (0.90, "90~95%"), (0.0, "<90%")]
WITHHELD = "판정보류"
OUT = OUT_DIR / "final"


def train(key: tuple, ref: pd.DataFrame) -> tuple[tuple, ShotAE]:
    """key = (용도, 제품, 입력, 기간, 기준 시점)."""
    cols = INPUTS[key[2]]
    return key, ShotAE(ref, cols, recording_resolution(ref, cols))


def gated_stream() -> tuple[pd.DataFrame, pd.DataFrame]:
    """생산 흐름에서 입력 검문(세팅 불일치)에 걸린 샷을 뺀다. 반환: (점수용 흐름, 검문 표)."""
    stream = production_stream()
    meta = pd.concat([pd.read_csv(OUT_DIR / "splits" / f, parse_dates=["ts"])[["product", "ts", "setting_ok"]]
                      for f in ("shots.csv", "external_shots.csv")])
    bad = meta.loc[~meta["setting_ok"], ["product", "ts"]].assign(gate="skip:setting_mismatch")
    key = pd.MultiIndex.from_frame(stream[["product", "ts"]])
    keep = ~key.isin(pd.MultiIndex.from_frame(bad[["product", "ts"]]))
    s = stream[keep].copy()
    # 검문으로 샷이 빠지면 세션 안 순서가 바뀌므로 다시 센다 (세션 경계는 그대로)
    s["pos_in_session"] = s.groupby(["product", "session"]).cumcount()
    return s.reset_index(drop=True), bad


def score_with(m: ShotAE, ps: pd.DataFrame) -> pd.DataFrame:
    """품목 생산 흐름 전체 점수: raw, 같은 세션 기준 비율, holdout 대비 위치(risk_pct, ratio_pct), 경보선 판정용 기준값."""
    raw = m(ps)
    ratio = adaptive_ratio(ps, raw)
    ho_raw = np.sort(m(m.holdout))
    ho_ratio = np.sort(ratio.loc[m.holdout.index].dropna().to_numpy())
    out = ps[["product", "ts"]].assign(
        ae_score=raw, ae_ratio=ratio.to_numpy(),
        risk_pct=np.searchsorted(ho_raw, raw, side="right") / len(ho_raw),
        ratio_pct=np.where(ratio.isna(), np.nan, np.searchsorted(ho_ratio, ratio.fillna(0), side="right") / len(ho_ratio)))
    out.attrs.update(thr_alarm=float(np.quantile(ho_ratio, ALARM_Q)), thr_now=float(np.quantile(ho_ratio, NOW_Q)),
                     ho_raw=tuple(ho_raw))   # ndarray를 attrs에 두면 pandas 2.2 concat·repr에서 ValueError
    return out


def band(ratio_pct: pd.Series) -> pd.Series:
    out = pd.Series(WITHHELD, index=ratio_pct.index, dtype=object)
    for lo, name in reversed(BANDS):
        out[ratio_pct >= lo] = name
    return out


def pava(t: pd.DataFrame) -> list[str]:
    """구간을 낮은 쪽부터 놓고 불량률이 줄어드는 인접 구간을 합친다(pool-adjacent-violators). 반환: 구간별 병합 그룹 이름."""
    blocks = [[name, b, n] for name, b, n in zip(t["risk_band"], t["bad"], t["shots"])]
    merged = []                      # [[구간 이름 목록, 불량, 샷]]
    for name, b, n in blocks:
        merged.append([[name], b, n])
        while len(merged) > 1 and merged[-2][1] / merged[-2][2] > merged[-1][1] / merged[-1][2]:
            last = merged.pop()
            merged[-1] = [merged[-1][0] + last[0], merged[-1][1] + last[1], merged[-1][2] + last[2]]
    group = {}
    for names, _, _ in merged:
        for nm in names:
            group[nm] = "+".join(names)
    return [group[nm] for nm in t["risk_band"]]


def calibration(models: dict, stream: pd.DataFrame, shots: pd.DataFrame) -> pd.DataFrame:
    """제공 기간 라벨 샷을 블록 시작 이전으로만 학습한 순위 모델로 점수화하고, 구간별 불량률을 구한다."""
    rows = []
    for p in PRODUCTS:
        ps = stream[stream["product"] == p]
        for b, g in shots[shots["product"] == p].groupby("block_id"):
            sc = score_with(models[("calib", p, *RANK_CONFIG[p], g["ts"].min())], ps)
            rows.append(g[["product", "ts", "y"]].merge(sc, on=["product", "ts"], validate="1:1"))
    d = pd.concat(rows, ignore_index=True)
    d["risk_band"] = band(d["ratio_pct"])
    t = d.groupby(["product", "risk_band"]).agg(shots=("y", "size"), bad=("y", "sum")).reset_index()
    t["raw_rate"] = t["bad"] / t["shots"]
    low_to_high = [b[1] for b in reversed(BANDS)]          # <90% → >=99.5%
    out = []
    for p, g in t.groupby("product"):
        sc = g[g["risk_band"] != WITHHELD].set_index("risk_band").reindex(low_to_high).dropna().reset_index().astype({"shots": int, "bad": int})
        sc["merged_group"] = pava(sc)
        w = g[g["risk_band"] == WITHHELD].assign(merged_group=WITHHELD)
        out.append(pd.concat([sc, w], ignore_index=True).assign(product=p))
    t = pd.concat(out, ignore_index=True)
    pooled = t.groupby(["product", "merged_group"])[["bad", "shots"]].transform("sum")
    t["defect_rate"] = pooled["bad"] / pooled["shots"]
    ci = [M.wilson(b, n) for b, n in zip(pooled["bad"], pooled["shots"])]
    t["defect_rate_lo"], t["defect_rate_hi"] = [c[0] for c in ci], [c[1] for c in ci]
    base = d.groupby("product")["y"].mean().rename("label_defect_rate")
    return t.merge(base, on="product")[["product", "risk_band", "shots", "bad", "raw_rate", "merged_group",
                                        "defect_rate", "defect_rate_lo", "defect_rate_hi", "label_defect_rate"]]


def day_ranks(pred: pd.DataFrame) -> pd.DataFrame:
    """같은 제품·같은 날 검문 통과 샷 안에서 점수 순위와 상위 k% 검사 여부."""
    pred = pred.assign(date=pred["ts"].dt.date)
    ok = pred["gate"] == "score"
    grp = pred[ok].groupby(["product", "date"])["ae_score"]
    pred.loc[ok, "day_rank"] = grp.rank(ascending=False, method="first")
    n = grp.transform("size")
    for k in BUDGETS:
        col = f"inspect_{k:.0%}".replace("%", "")
        pred[col] = False
        pred.loc[ok, col] = pred.loc[ok, "day_rank"] <= np.ceil(n * k)
    pred["day_rank"] = pred["day_rank"].astype("Int64")
    return pred.drop(columns="date")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", choices=("external", "provided"), default="external")
    target = ap.parse_args().target
    OUT.mkdir(parents=True, exist_ok=True)

    stream, gate = gated_stream()
    shots = load_shots("labeled")
    provided = stream[stream["src"] != "external"]
    t_end = provided["ts"].max() + pd.Timedelta(seconds=1)
    keys = {("final", p, *RANK_CONFIG[p], t_end) for p in PRODUCTS} | {("final", p, *ALARM_CONFIG[p], t_end) for p in PRODUCTS}
    keys |= {("calib", p, *RANK_CONFIG[p], g["ts"].min()) for p in PRODUCTS
             for _, g in shots[shots["product"] == p].groupby("block_id")}
    keys = sorted(keys, key=str)
    refs = {k: reference_shots(provided if k[0] == "final" else stream, k[1], k[4], k[3]) for k in keys}
    with ProcessPoolExecutor(max_workers=min(7, len(keys))) as ex:
        models = dict(ex.map(train, keys, [refs[k] for k in keys]))

    calib = calibration(models, stream, shots)
    calib.to_csv(OUT / "calibration.csv", index=False, encoding="utf-8-sig")

    meta = pd.read_csv(OUT_DIR / "splits" / ("external_shots.csv" if target == "external" else "shots.csv"),
                       parse_dates=["ts"])
    preds, info = [], []
    for p in PRODUCTS:
        ps = stream[stream["product"] == p]
        rk, ak = ("final", p, *RANK_CONFIG[p], t_end), ("final", p, *ALARM_CONFIG[p], t_end)
        rs, as_ = score_with(models[rk], ps), score_with(models[ak], ps)
        for role, k, s in (("rank", rk, rs), ("alarm", ak, as_)):
            models[k].save(OUT / f"ae_{role}_{p}.pt", inputs=k[2], period_days=k[3], holdout_scores=np.asarray(s.attrs["ho_raw"]),
                           threshold_alarm=s.attrs["thr_alarm"], threshold_now=s.attrs["thr_now"])
            info.append(dict(product=p, role=role, inputs=k[2], n_inputs=len(models[k].cols),
                             period=f"{k[3]}d" if k[3] else "all", ref_shots=len(refs[k]), ref_start=refs[k]["ts"].min(),
                             ref_end=refs[k]["ts"].max(), epochs_mean=np.mean(models[k].epochs),
                             threshold_alarm=s.attrs["thr_alarm"], threshold_now=s.attrs["thr_now"]))
        sc = rs.copy()
        sc["risk_band"] = band(sc["ratio_pct"])
        sc["inspect_now"] = sc["ratio_pct"] >= NOW_Q
        sc["startup_window"] = (ps["pos_in_session"] < STARTUP_SHOTS).to_numpy()
        warn = (as_["ae_ratio"] > as_.attrs["thr_alarm"]).fillna(False)
        sc = sc.assign(alarm_ratio=as_["ae_ratio"].to_numpy(), alarm_withheld=as_["ae_ratio"].isna().to_numpy(),
                       shot_alarm=warn.to_numpy(), process_alarm=process_alarm(ps, warn).to_numpy())
        sc = sc.merge(calib[calib["product"] == p][["risk_band", "defect_rate", "defect_rate_lo", "defect_rate_hi"]],
                      on="risk_band", how="left")
        m = meta[meta["product"] == p][["product", "ts", "shot_id", "block_id", "y"]]
        m = m.merge(gate, on=["product", "ts"], how="left").fillna({"gate": "score"})
        preds.append(m.merge(sc, on=["product", "ts"], how="left", validate="1:1"))
    pred = day_ranks(pd.concat(preds, ignore_index=True))
    assert pred.loc[pred["gate"] == "score", "ae_score"].notna().all(), "검문 통과 샷이 생산 흐름에 없음"
    for c in ("inspect_now", "startup_window", "shot_alarm", "process_alarm"):
        pred[c] = pred[c].astype("boolean").fillna(False).astype(bool)

    cols = ["product", "shot_id", "ts", "block_id", "gate", "ae_score", "risk_pct", "ratio_pct", "risk_band",
            "defect_rate", "defect_rate_lo", "defect_rate_hi", "inspect_now", "startup_window", "day_rank", "inspect_10", "inspect_20",
            "ae_ratio", "alarm_ratio", "shot_alarm", "process_alarm", "alarm_withheld"]
    pred[cols].to_csv(OUT / f"predictions_{target}_shots.csv", index=False, encoding="utf-8-sig")
    rows = pd.read_parquet(OUT_DIR / "data" / f"{'external' if target == 'external' else 'labeled'}_rows.parquet")
    parts = rows[["_id", "product", "ts", "side", "PART_NAME"]].merge(pred[cols], on=["product", "ts"], how="inner")
    parts.to_csv(OUT / f"predictions_{target}_parts.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(info).to_csv(OUT / "final_info.csv", index=False)

    # 최종 확인 (외삽): 이 숫자로 설정을 바꾸지 않는다. 분모 = 라벨 샷 기준(그날 전체 생산량을 모름)
    pd.set_option("display.width", 250)
    print(pd.DataFrame(info).round(4).to_string(index=False))
    print("\n[불량률 대응표] 제공 기간 라벨 샷, 블록 시작 이전으로만 학습한 순위 모델 기준")
    print(calib.round(4).to_string(index=False))
    print(f"\n예측 {len(pred)}샷 / {len(parts)}부품 (검문 skip {int((pred['gate'] != 'score').sum())}샷)"
          f" → outputs/final/predictions_{target}_*.csv")
    if target == "external":
        chk = pred[pred["gate"] == "score"].rename(columns={"ae_score": "score"}).assign(
            order_idx=lambda d: d.groupby("product").cumcount(), event_id="")
        for p, g in chk.groupby("product"):
            r = {f"found@{k:.0%}": sum(M.fold_metrics(f)[f"found@{k:.0%}"] for _, f in g.groupby("block_id"))
                 for k in BUDGETS}
            bad = g["y"] == 1
            print(f"[최종 확인] {p}: 불량 {int(bad.sum())}샷 중 10% 검사 {r['found@10%']:.1f}, 20% 검사 {r['found@20%']:.1f}"
                  f" / 실시간 검사 {int(g['inspect_now'].sum())}샷({g['inspect_now'].mean():.1%})에 불량"
                  f" {int((g['inspect_now'] & bad).sum())}샷 / 세션 초반 {int(g['startup_window'].sum())}샷에 불량"
                  f" {int((g['startup_window'] & bad).sum())}샷"
                  f" / 샷 경고 양품 {g.loc[~bad, 'shot_alarm'].mean():.1%}, 불량 {int((g['shot_alarm'] & bad).sum())}샷")
            print(g.groupby("risk_band").agg(shots=("y", "size"), bad=("y", "sum")).T.to_string())


if __name__ == "__main__":
    main()
