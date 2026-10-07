"""history matching 400세트의 ABC 가중치 (Beaumont et al. 2002식 가우스 커널). python -m bench.abc_weights

이유 (2026-10-07): 실측 습도 로트 RR(1.30, 구간 1.06~1.63)과 교체 후 집중 오즈비(3.3)의 관측 불확실성이 커서, 비타당도 < 3 판정으로는
  습도 효과가 약한 세트(RR ≈ 1.07)를 걸러내지 못함. 가중치로 실측에 가까운 세트를 더 자주 쓰게 한다.
설정 (결과 보기 전 고정): w ∝ exp(−½ Σ_k (sim_k − obs_k)² / (관측² + 불일치² + 시뮬²)), 6개 목표 모두 (twin/priors.py와 같은 값).
  대상 = wave 2 400세트 전체. 유효 표본 수 ESS = (Σw)² / Σw² 보고. 결과 표의 열 'w'를 실험에서 추출 확률로 사용
결과: outputs/twin/hm_weighted.csv
"""
import numpy as np
import pandas as pd

from src.config import OUT_DIR
from twin.priors import PRIORS, TARGETS

SIM_SD = {"log_lot_rate": 0.162, "gas_share": 0.018, "startup_share": 0.013, "gas_near_short": 0.045, "log_order_or": 0.137, "log_rh_rr": 0.096}


def main():
    A = pd.read_csv(OUT_DIR / "twin" / "hm_all.csv")
    ll = np.zeros(len(A))
    for k, (obs, so, md) in TARGETS.items():
        ll += -0.5 * (A[k] - obs) ** 2 / (so ** 2 + md ** 2 + SIM_SD[k] ** 2)
    w = np.exp(ll - np.nanmax(ll)); w = np.nan_to_num(w); w /= w.sum()
    A["w"] = w
    ess = 1 / np.sum(w ** 2)
    A.to_csv(OUT_DIR / "twin" / "hm_weighted.csv", index=False)
    wm = lambda c: float(np.sum(w * A[c]))
    acc = A[A["accepted"]]
    print(f"ESS = {ess:.1f} / {len(A)}")
    rows = []
    for k, (obs, _, _) in TARGETS.items():
        f = np.exp if k.startswith("log_") else (lambda x: x)
        rows.append({"요약통계": k, "실측 목표": f(obs), "통과 세트 중앙값": f(acc[k].median()), "ABC 가중 평균": f(wm(k))})
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print("가중 파라미터 (평균):", {p: round(wm(p), 5) for p in PRIORS})


if __name__ == "__main__":
    main()
