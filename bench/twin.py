"""실측 재생형 디지털 트윈: 실제 생산 흐름 위에 불량 시나리오를 얹고 검사 정책을 비교. python -m bench.twin [--models=...]

왜 '재생형'인가: 학습형 생성 시뮬레이터는 현실성 기준 미통과(bench.sim gate). 그래서 공정값·시각·생산지시·습도는
  실측 그대로 재생하고, 관측할 수 없는 '불량 발생'만 시나리오로 만든다.

구성 (2026-10-07, 결과 보기 전 고정)
  흐름     : CN7·RG3 정제 샷 전체(world shots, setting_ok) 중 탐지 모델 학습 30일 밖. 실제 세션·생산지시(lot)·습도(rh, z)
  불량 유형 (기본 구성 = 라벨 52샷: CN7·RG3, 제공+외삽)
    A형 설비 급변 8%   : CN7 미성형 2 + 가스+미성형 2. 발생 샷에 10/16 실측 변화(A_SHIFT) × LogNormal(0, 0.5) 크기를
                         1~3샷 넣는다(공정값에 보임). 탐지 모델 점수는 주입 후 다시 계산
    초기형 10%          : 초기허용불량 5. 생산지시 교체 후 50샷 안에서만 발생 (실제 5/5가 교체 직후)
    숨은형 82%          : 가스 33 + RG3 미성형 10. 공정값 변화 없음. 1~5샷 묶음(가스-미성형 동반, 04 문서)
                         발생률 ∝ RR_h^rh × (RR_o if 교체 후 50샷)
  상대위험 (데이터)  : RR_h = 1.30 / 습도 1SD (다른 제품 694로트, world.pipeline_sim B 모듈, 시간 순위 포함)
                       RR_o = 3.0 (우리 불량의 교체 후 50샷 비율 CN7 45%·RG3 31% vs 양품 18%·13% → 오즈비 3.0~3.7 중 작은 값,
                       기술 통계·사건 적음)
  전체 불량률 시나리오: 0.5% / 1% / 2% (샷 기준, 가정). 정책 비교는 '검출 비율'이라 이 값에 거의 무관
  정책 (샷 검사 대상 선정)
    P0 무작위 k%                  : k = P3와 같은 검사량 (같은 예산 비교)
    P1 모델 경고 + 다음 2샷
    P2 P1 + 생산지시 교체 후 50샷
    P3 P2 + 나머지에서 무작위 2% × RR_h^rh (습도 가중)
  반복: 시드 20회. 보고: 검사량 %, 유형별·전체 검출 %, (P3 − P0) 같은 검사량 대비 이득
  주의: 불량 발생 규칙은 데이터에서 온 방향·크기를 쓴 '가정'이다. 결론은 '이 가정이라면'으로 읽는다.
결과: outputs/bench/twin_policy.csv, twin_policy_raw.csv
"""
import sys

import numpy as np
import pandas as pd

from src.config import FEATS, SEED
from . import detectors as det
from .scenario import MIX, after_order_mask, ORDER_N, RATES, SCENARIOS, SEEDS, policies, score_with_injections, simulate_defects
from .sim import OUT, ours


def timeline() -> pd.DataFrame:
    d = ours()
    out = []
    for p, g in d.groupby("product"):
        tw = det.train_window(p)
        g = g[(g["ts"] < tw["ts"].min()) | (g["ts"] > tw["ts"].max())].sort_values("ts").reset_index(drop=True)
        g["session"] = det.sessions_of(g["ts"])
        g["after_order"] = after_order_mask(g, ORDER_N)
        g["rh"] = g["rh"].fillna(0)
        out.append(g)
    return pd.concat(out, ignore_index=True)


def main():
    arg = next((a.split("=")[1] for a in sys.argv if a.startswith("--models=")), None)
    models = arg.split(",") if arg else list(det.REGISTRY)
    tl = timeline()
    print("흐름:", tl.groupby("product").agg(shots=("ts", "size"), after_order=("after_order", "mean")).round(3).to_dict())
    rng = np.random.default_rng(SEED)
    rows = []
    for prod, g in tl.groupby("product"):
        g = g.reset_index(drop=True)
        dets = {}
        for m in models:
            d = det.load(m, prod)
            d.base = np.concatenate([d.score(b[FEATS], np.zeros(len(b), int)) for _, b in g.groupby("session", sort=False)])
            dets[m] = d
        for scen, (rr_h, rr_o, st) in SCENARIOS.items():
          for rate in RATES:
            for seed in range(SEEDS):
                typ, inj = simulate_defects(g, rate, rng, rr_h, rr_o, st)
                for m, d in dets.items():
                    s = score_with_injections(g, d, inj) if inj else d.base
                    warn = np.nan_to_num(s) > d.thr
                    for pol, sel in policies(g, warn, rng).items():
                        r = {"scenario": scen, "product": prod, "model": m, "rate": rate, "seed": seed, "policy": pol, "inspect_%": 100 * sel.mean(),
                             "defects": int((typ != "").sum()), "caught_%": 100 * sel[typ != ""].mean()}
                        for t in MIX:
                            k = typ == t
                            r[f"caught_{t}_%"] = 100 * sel[k].mean() if k.any() else np.nan
                        rows.append(r)
        print(f"  {prod} 완료", flush=True)
    raw = pd.DataFrame(rows)
    raw.to_csv(OUT / "twin_policy_raw.csv", index=False)
    cols = ["inspect_%", "caught_%"] + [f"caught_{t}_%" for t in MIX]
    t = raw.groupby(["scenario", "product", "model", "policy"])[cols].mean().reset_index()
    t.to_csv(OUT / "twin_policy.csv", index=False)
    pd.set_option("display.width", 250)
    print("[운영 시뮬레이션] 시드 20 × 불량률 3 평균 (base 시나리오)"); print(t[t["scenario"] == "base"].round(1).to_string(index=False))
    gain = raw.pivot_table(index=["scenario", "product", "model", "rate", "seed"], columns="policy", values="caught_%")
    gain = (gain["P3 P2+습도가중 무작위"] - gain["P0 무작위(같은 검사량)"]).groupby(["scenario", "product", "model"]).agg(
        ["mean", lambda x: np.percentile(x, 5), lambda x: np.percentile(x, 95)])
    gain.columns = ["P3−P0 검출 %p", "5%", "95%"]
    gain.to_csv(OUT / "twin_gain.csv")
    print("[같은 검사량에서 P3 − 무작위, 시나리오별]"); print(gain.round(1).to_string())


if __name__ == "__main__":
    main()
