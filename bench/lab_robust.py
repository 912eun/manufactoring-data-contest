"""실험 환경 결론의 가정 민감도: 근거가 약한 가정을 문헌 범위로 바꿔도 결론이 유지되는가. python -m bench.lab_robust

설정 (2026-10-07, 결과 보기 전 고정)
  바꾸는 가정 (하나씩, 나머지는 bench.lab 기준)
    벤트 막힘 속도   : 기준 6e-4/샷(약 1,700샷에 막힘 1) → 문헌 '첨가제 많은 수지 수천 샷' 1/5,000, '깨끗한 수지 수만 샷' 1/30,000
    교체 시 초기형 위험: 기준 0.1 → 0.5, 1.0 (업계: 기동·교체 후 버리는 개수 10~50개)
    습도 배율        : 기준 1.30 → 1.0 (효과 없음)
    추가 센서 잡음   : 기준 → 3배 (센서가 문헌만큼 깨끗하지 않을 때)
  판정할 결론 (기준에서 나온 것)
    C1 공정값 모델은 숨은 불량(가스·벤트 미성형)을 거의 못 잡는다 (P1 검출 < 10%)
    C2 P3(경고+교체·기동후30+습도 가중)가 같은 검사량 무작위보다 낫다 (차이 5% 구간 > 0)
    C3 추가 센서(P4)가 같은 검사량 무작위보다 크게 낫다 (차이 5% 구간 > 0)
  모델: ae, speed_rule. 제품당 60일
결과: outputs/bench/lab_robust.csv
"""
from dataclasses import replace

import numpy as np
import pandas as pd

from src.config import SEED
from twin import sim as T
from twin.policy import run_day
from . import detectors as det
from .lab import POL, base_params, detector_scores, run_pol, TYPES
from .run import OUT

N = 60
SCEN = {"기준": {}, "벤트 막힘 1/5,000샷": dict(vent_rate=1 / 5000), "벤트 막힘 1/30,000샷": dict(vent_rate=1 / 30000),
        "교체 초기형 0.5": dict(order_startup=0.5), "교체 초기형 1.0": dict(order_startup=1.0), "습도 효과 없음": dict(rh_rr=1.0),
        "센서 잡음 ×3": "sensor3"}


def main():
    rows = []
    orig_sensors = T.sensors
    for prod in ("CN7", "RG3"):
        dets = {n: det.load(n, prod) for n in ("ae", "speed_rule")}
        for sname, over in SCEN.items():
            if over == "sensor3":
                import twin.policy as P
                P.sensors = lambda d, t, V, m=None, e=0: orig_sensors(d, t, V, m, e) + np.r_[0.16, 0.30, 0.20] * d.noise_sensor[t]
                over = {}
            rng = np.random.default_rng(SEED + 11)
            base = replace(base_params(prod), **over)
            for k in range(N):
                p = T.sample_params(rng, {kk: v for kk, v in T.RAND_TRAIN.items() if kk not in over}, base)
                d = T.generate_day(rng, p)
                sc = detector_scores(d, dets)
                for n, m in dets.items():
                    res = {name: run_pol(d, sc[n], m.thr, pol, k) for name, pol in POL.items()}
                    for tag, ref in (("P0_3", "P3 P2+습도가중 무작위1%"), ("P0_4", "P4 P3+추가 센서")):
                        res[tag] = run_pol(d, np.zeros(len(d.X)), np.inf, {"r_rand": res[ref]["inspected"] / len(d.X)}, k)
                    r = {"product": prod, "scenario": sname, "model": n, "day": k, "shots": len(d.X), "defects": res["P0_3"]["defects"],
                         "hidden": res["P0_3"]["n_gas"] + res["P0_3"]["n_short_vent"]}
                    for name, o in res.items():
                        r[f"found|{name}"] = sum(o[f"found_{t}"] for t in TYPES)
                    r["hidden_found_P1"] = res["P1 경고+앞뒤10"]["found_gas"] + res["P1 경고+앞뒤10"]["found_short_vent"]
                    rows.append(r)
            import twin.policy as P
            P.sensors = orig_sensors
        print(f"  {prod} 완료", flush=True)
    d = pd.DataFrame(rows)
    rng = np.random.default_rng(SEED)
    out = []
    for (prod, s, n), g in d.groupby(["product", "scenario", "model"], sort=False):
        def gain(a, b):
            diff = (g[f"found|{a}"] - g[f"found|{b}"]).to_numpy(); dd = g["defects"].to_numpy()
            bs = [diff[i].sum() / dd[i].sum() for i in (rng.integers(len(dd), size=len(dd)) for _ in range(1000))]
            return 100 * diff.sum() / dd.sum(), 100 * np.percentile(bs, 5)
        g3, lo3 = gain("P3 P2+습도가중 무작위1%", "P0_3")
        g4, lo4 = gain("P4 P3+추가 센서", "P0_4")
        hid = 100 * g["hidden_found_P1"].sum() / max(g["hidden"].sum(), 1)
        out.append({"product": prod, "scenario": s, "model": n, "불량/1000샷": 1000 * g["defects"].sum() / g["shots"].sum(),
                    "숨은 불량 비중 %": 100 * g["hidden"].sum() / g["defects"].sum(), "C1 P1 숨은 불량 검출 %": hid,
                    "C2 P3−무작위 %p": g3, "C2 하한5%": lo3, "C3 P4−무작위 %p": g4, "C3 하한5%": lo4,
                    "C1": hid < 10, "C2": lo3 > 0, "C3": lo4 > 0})
    t = pd.DataFrame(out)
    t.to_csv(OUT / "lab_robust.csv", index=False)
    pd.set_option("display.width", 250)
    print(t.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
