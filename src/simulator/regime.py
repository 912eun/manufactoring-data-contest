"""경보 모델의 학습 운영 조건(설정 구간) 의존성 (보고서 4.3.4). python -m src.simulator.regime

설정 (2026-10-08, 결과 보기 전 고정)
  가상 세션 : 월드 모델 v10으로 제품당 20일 정상 공정값 생성 (bench.physics.world_sessions, 시드 SEED+950/951), 60샷 이상 세션
  설정 구간 : 세션의 사이클 변수 중앙값이 모델 학습 데이터 범위(0.5~99.5% 분위) 밖인 변수 수 n_out.
              n_out ≤ 1 = '같은 설정 구간', 2 이상 = '다른 설정 구간'. 학습 범위는 실측 학습 구간 기준(가상 학습 AE도 배포 모델과 같은 범위로 구분)
  주입      : 세션당 5곳(21번째 샷 이후), 10/16 실측 급변(A_SHIFT) × 0.25·1·2를 2샷 동안 더하고, 그 샷~다음 2샷 안 경고 여부
  모델      : final_deploy(실측 학습 제출 모델), final_sim_clean(가상 데이터 학습)
결과: outputs/simulator/regime_check.csv (세션 × 모델 행), 화면에 구간별 평균
"""
import numpy as np
import pandas as pd

from src.config import FEATS, OUT_DIR, SEED
from src.simulator.mechanism import A_SHIFT
from . import detectors as det
from .physics import world_sessions
from .real_eval import shot_stream

OUT = OUT_DIR / "simulator"
NAMES = ["final_deploy", "final_sim_clean"]
SCALES, N_INJ, N_DAYS = (0.25, 1.0, 2.0), 5, 20


def main():
    shift = np.array([A_SHIFT.get(c, 0.0) for c in FEATS])
    cyc = det.CYCLE
    rows = []
    stream = shot_stream()
    for prod in ("CN7", "RG3"):
        st = stream[stream["product"] == prod]
        sim = world_sessions(prod, N_DAYS, SEED + 950 + (0 if prod == "CN7" else 1))
        sim = sim[sim.groupby("session")["session"].transform("size") >= 60]
        dets = {n: det.load(n, prod) for n in NAMES}
        span = dets["final_deploy"].span                                # 학습 범위 = 실측 학습 구간
        tw = st[(st["ts"] >= span[0]) & (st["ts"] <= span[1])]
        lo, hi = tw[cyc].quantile(0.005), tw[cyc].quantile(0.995)
        rng = np.random.default_rng(SEED)
        for _, g in sim.groupby("session"):
            X0 = g[FEATS].reset_index(drop=True)
            z = np.zeros(len(X0), int)
            m = X0[cyc].median()
            nout = int(((m < lo) | (m > hi)).sum())
            ks = [int(rng.integers(20, len(X0) - 6)) for _ in range(N_INJ)]
            for n, d in dets.items():
                r = {"product": prod, "group": "same" if nout <= 1 else "diff", "nout": nout, "model": n,
                     "base": float((np.nan_to_num(d.score(X0, z)[20:]) > d.thr).mean())}
                for sc in SCALES:
                    hit = 0
                    for k in ks:
                        Xi = X0.copy()
                        Xi.iloc[k:k + 2] += sc * shift
                        hit += int((np.nan_to_num(d.score(Xi, z)[k:k + 3]) > d.thr).any())
                    r[f"x{sc}"] = hit / len(ks)
                rows.append(r)
    D = pd.DataFrame(rows)
    D.to_csv(OUT / "regime_check.csv", index=False)
    pd.set_option("display.width", 250)
    print("세션 수:\n", D.groupby(["product", "model", "group"]).size().unstack().to_string())
    print("[설정 구간별 급변 검출 (그 샷~다음 2샷)]")
    print(D.groupby(["product", "model", "group"])[["base", "x0.25", "x1.0", "x2.0"]].mean().unstack("group").round(3).to_string())


if __name__ == "__main__":
    main()
