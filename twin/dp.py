"""E5 가치 반복(동적 계획법)으로 구한 '벤트 청소 시점' 오라클: python -m twin.dp

강의(RL Slides 02: Bellman 방정식, 가치 반복)의 틀을 그대로 쓴다. 숨은 상태 V(벤트 막힘)를 안다고 가정한 MDP:
  상태  s = V 구간 (0~2, 0.01 간격)
  행동  a ∈ {계속, 청소}
  전이  계속: V → V + vent_rate (구간 간격보다 작아 확률적으로 한 칸 위: vent_rate/0.01), 청소: V → 0
  비용  계속: 에피소드 시작 확률 h(V) × 에피소드당 기대 불량 수 × 유출 비용 / 청소: c_clean
  할인  γ = 0.999 (샷 단위)
→ 최적 정책은 'V가 임계 V*를 넘으면 청소'. c_clean을 바꿔 V*가 어떻게 바뀌는지 본다.
그다음 V*를 벤트 센서 임계로 써서 시뮬레이터에서 Monte Carlo 정책 평가 (강의 Slides 03의 MC 예측과 같은 방식).
V를 직접 볼 수 있다는 가정이므로 '센서가 있을 때의 상한'이다.
결과: outputs/twin/e5_dp.csv
"""
from dataclasses import replace

import numpy as np
import pandas as pd

from src.config import OUT_DIR
from .experiments import POLICIES, evaluate, summarize
from .sim import RAND_TRAIN, Params, episode_start_prob

DV, VMAX, GAMMA = 0.01, 2.0, 0.999


def value_iteration(p: Params, detect=0.0, tol=1e-6, max_iter=200000):
    v = np.arange(0, VMAX + DV, DV)
    n = len(v)
    defects_per_ep = (p.ep_len_min + p.ep_len_max) / 2 * p.ep_gas + p.ep_tail * p.ep_short
    c_run = np.array([episode_start_prob(p, x) for x in v]) * defects_per_ep * p.c_escape * (1 - detect)
    up = min(p.vent_rate / DV, 1.0)
    V = np.zeros(n)
    for it in range(max_iter):
        nxt = np.r_[V[1:], V[-1]]
        q_run = c_run + GAMMA * ((1 - up) * V + up * nxt)
        q_clean = p.c_clean + c_run[0] + GAMMA * ((1 - up) * V[0] + up * V[1])
        new = np.minimum(q_run, q_clean)
        if np.max(np.abs(new - V)) < tol:
            break
        V = new
    clean = q_clean <= q_run
    v_star = v[np.argmax(clean)] if clean.any() else np.inf
    return v_star, it


def main() -> None:
    out = OUT_DIR / "twin"
    rows = []
    for c_clean in (5, 20, 50, 100, 200):
        p = replace(Params(), c_clean=c_clean)
        v_star, it = value_iteration(p)
        rows.append({"c_clean": c_clean, "V*": v_star, "반복": it,
                     "V*까지 샷(0부터)": v_star / p.vent_rate if np.isfinite(v_star) else np.inf})
    t = pd.DataFrame(rows)
    print("[가치 반복] 청소 비용별 최적 청소 임계 V*")
    print(t.round(3).to_string(index=False))
    # 명목 비용(20)의 V*를 벤트 센서 임계로: 센서 값 = V + 0.5×(에피소드 중) + 잡음
    v_star = float(t.loc[t["c_clean"] == 20, "V*"].iloc[0])
    pols = {"E5 DP 임계 (센서)": dict(thr=6, r_rand=0.01, startup_n=30, retro_n=10, vent_thr=v_star),
            "P4 07 + 추가 센서": POLICIES["P4 07 + 추가 센서"], "P3 07 파이프라인": POLICIES["P3 07 파이프라인"]}
    s = summarize(evaluate(pols, RAND_TRAIN, n_days=200, seed0=500))
    s.insert(0, "V*", v_star)
    s.to_csv(out / "e5_dp.csv")
    t.to_csv(out / "e5_dp_thresholds.csv", index=False)
    pd.set_option("display.width", 250)
    print(s[["불량/1000샷", "유출/1000샷", "검사율%", "청소/일", "비용/일", "비용 95%CI"]].round(1).to_string())


if __name__ == "__main__":
    main()
