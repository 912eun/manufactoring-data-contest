"""불량 메커니즘 파라미터의 전역 민감도 (Morris 선별법). python -m bench.morris

근거: Saltelli & Annoni 2010(한 번에 하나 바꾸기는 상호작용을 놓침), Morris 1991, Campolongo et al. 2007(μ*).
설정 (2026-10-07, 결과 보기 전 고정)
  입력   : twin/priors.py의 14개 파라미터를 사전 범위의 [0, 1] 단위로 (로그 범위는 로그 단위). 4수준, Δ = 2/3, 궤적 r = 10 → 150회 실행
  실행   : 월드 모델 시험장(bench.wm_lab.make_day) CN7·RG3 각 5일. 같은 궤적 안의 실행은 같은 난수 시드(공통 난수)
  출력 y : (1) 불량/1,000샷 (2) 숨은 불량(가스·벤트 미성형) 비중 (3) P3 − 같은 검사량 무작위 검출 %p (4) P4(센서) − 같은 검사량 무작위 %p
           탐지 모델 = AE(임시). 정책 정의는 bench.lab과 같음
  지표   : μ* = |EE| 평균 (영향 크기), σ = EE 표준편차 (상호작용·비선형). 출력별로 μ* 순위
결과: outputs/bench/morris_ee.csv, morris.csv
--v5 (2026-10-07, 최종 구성): 사전 범위 = twin.priors.PRIORS_V5 (19개: 벤트 v2 정비 주기, 로트 성향, 에피소드·수분 구간 길이, 공통 원인 포함),
  하루 시작 벤트 막힘 = 정비 주기 안 정상상태 U(0, 속도 × 정비 주기), 탐지 모델 = 최종 AE 배포 설정(final_deploy). 궤적 10 → 200회 실행.
  결과 morris_v5_ee.csv, morris_v5.csv
"""
import sys

import numpy as np
import pandas as pd

from src.config import OUT_DIR, SEED
from twin.policy import run_day
from twin.priors import PRIORS, PRIORS_V5
from . import detectors as det
from .lab import POL, TYPES, run_pol
from .run import OUT
from . import wm_lab as W

V5 = "--v5" in sys.argv
SPACE = PRIORS_V5 if V5 else PRIORS
R, LEVELS, DAYS = 10, 4, 5
NAMES = list(SPACE)
K = len(NAMES)
DELTA = LEVELS / (2 * (LEVELS - 1))


def to_theta(u):
    th = {}
    for (n, (kind, lo, hi)), x in zip(SPACE.items(), u):
        th[n] = float(np.exp(np.log(lo) + x * (np.log(hi) - np.log(lo)))) if kind == "log" else float(lo + x * (hi - lo))
    if V5:
        th["ep_len_min"] = 1
        th["ep_len_max"] = int(round(th["ep_len_max"]))
    return th


def trajectory(rng):
    grid = np.arange(LEVELS - 1 - int(DELTA * (LEVELS - 1)) + 1) / (LEVELS - 1)
    x = rng.choice(grid, K)
    pts, order = [x.copy()], rng.permutation(K)
    for i in order:
        x = x.copy()
        x[i] = x[i] + DELTA if x[i] + DELTA <= 1 + 1e-9 else x[i] - DELTA
        pts.append(x)
    return pts, order


def outputs(theta, seed, v9, model, ctx, stats, dets):
    tot = {"shots": 0, "defects": 0, "hidden": 0, "f3": 0, "f0": 0, "f4": 0, "f0p": 0}
    for prod in ("CN7", "RG3"):
        rng = np.random.default_rng(seed + (0 if prod == "CN7" else 7))
        for k in range(DAYS):
            v0 = rng.uniform(0, theta["vent_rate"] * theta["pm_interval"]) if V5 else None
            d = W.make_day(prod, {"set": -1, **theta}, rng, v9, model, ctx[prod], stats, v0)
            sc = np.nan_to_num(dets[prod].score(pd.DataFrame(d.X, columns=W.FEATS), d.session), nan=0.0)
            res = {n: run_pol(d, sc, dets[prod].thr, POL[n], k) for n in ("P3 P2+습도가중 무작위1%", "P4 P3+추가 센서")}
            r0 = run_pol(d, np.zeros(len(d.X)), np.inf, {"r_rand": res["P3 P2+습도가중 무작위1%"]["inspected"] / len(d.X)}, k)
            r0p = run_pol(d, np.zeros(len(d.X)), np.inf, {"r_rand": res["P4 P3+추가 센서"]["inspected"] / len(d.X)}, k)
            f = lambda o: sum(o[f"found_{t}"] for t in TYPES)
            o3 = res["P3 P2+습도가중 무작위1%"]
            tot["shots"] += o3["shots"]; tot["defects"] += o3["defects"]; tot["hidden"] += o3["n_gas"] + o3["n_short_vent"]
            tot["f3"] += f(o3); tot["f0"] += f(r0); tot["f4"] += f(res["P4 P3+추가 센서"]); tot["f0p"] += f(r0p)
    dd = max(tot["defects"], 1)
    return {"불량/1000샷": 1000 * tot["defects"] / tot["shots"], "숨은 불량 비중": tot["hidden"] / dd,
            "P3−무작위 %p": 100 * (tot["f3"] - tot["f0"]) / dd, "P4−무작위 %p": 100 * (tot["f4"] - tot["f0p"]) / dd}


def main():
    from bench.sim import ours, z_stats
    v9, model = W.world()
    stats = z_stats(ours())
    ctx = {p: W.contexts(p) for p in ("CN7", "RG3")}
    dets = {p: det.load("final_deploy" if V5 else "ae", p) for p in ("CN7", "RG3")}
    pre = "morris_v5" if V5 else "morris"
    rng = np.random.default_rng(SEED)
    rows = []
    for tr in range(R):
        pts, order = trajectory(rng)
        seed = SEED + 1000 * tr                                         # 궤적 안 공통 난수
        ys = [outputs(to_theta(p), seed, v9, model, ctx, stats, dets) for p in pts]
        for j, i in enumerate(order):
            step = pts[j + 1][i] - pts[j][i]
            for key in ys[0]:
                rows.append({"traj": tr, "param": NAMES[i], "output": key, "EE": (ys[j + 1][key] - ys[j][key]) / step})
        print(f"궤적 {tr + 1}/{R}", flush=True)
    E = pd.DataFrame(rows); E.to_csv(OUT / f"{pre}_ee.csv", index=False)
    M = E.groupby(["output", "param"])["EE"].agg(mu_star=lambda x: np.abs(x).mean(), mu="mean", sigma="std").reset_index()
    M.to_csv(OUT / f"{pre}.csv", index=False)
    pd.set_option("display.width", 250)
    for out, g in M.groupby("output"):
        print(f"\n[{out}] μ* 상위 6"); print(g.sort_values("mu_star", ascending=False).head(6).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
