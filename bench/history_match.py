"""가상 사출기 불량 메커니즘 파라미터의 history matching. python -m bench.history_match

근거·사전 범위·목표: twin/priors.py (2026-10-07, 실행 전 고정)
절차
  1. 라틴 하이퍼큐브로 사전 범위에서 400세트
  2. 세트마다 CN7·RG3 프로필 각 20일(하루 1,300샷, 생산지시 교체 0.005/샷, 하루 습도 z ~ N(0,1)) 시뮬레이션, 정비 없음
  3. 요약통계 6개 (두 제품 합산)
     - 로트 불량률 중앙값: 로트 = 하루 시작·생산지시 교체로 나뉜 구간(50샷 이상), log(max(중앙값, 1e-4))
     - 가스 포함 불량 비중, 초기 불량 비중 (불량 샷 기준)
     - 가스-미성형 동반: 미성형 없는 가스 샷 중 같은 세션 ±10샷 안에 미성형(벤트·설비)이 있는 비율
     - 교체 후 집중 오즈비: 재시작(냉간 기동·교체) 후 50샷 안 비율, 불량 vs 양품
     - 습도 로트 RR: 로트 불량 수 ~ 그날 습도 z, offset log(샷 수) Poisson 회귀
  4. 시뮬레이션 분산: 예비 실행(세트 6개 × 시드 4개)에서 요약통계별 반복 간 SD의 중앙값
  5. 비타당도 I = |sim − obs| / sqrt(관측² + 불일치² + 시뮬²), 모든 목표에서 I < 3이면 타당한 세트 (Vernon et al. 2010의 3σ 규칙)
--v2: 벤트 v2 (며칠 누적 + 정비 초기화, twin/priors.PRIORS_V2). 결과는 outputs/twin/v2/
결과: outputs/twin/hm_all.csv, hm_accepted.csv, hm_summary.csv (wave 1 결과는 outputs/twin/wave1/)
"""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np
import pandas as pd
import statsmodels.api as sm

from src.config import OUT_DIR, SEED
from twin import sim as T
from twin.policy import run_day
from twin.priors import PRIORS, TARGETS, sample
from twin.profile import load as load_profile

N_SETS, N_DAYS, ORDER_RATE = 400, 20, 0.005
OUT = OUT_DIR / "twin"
_PROF = {}


def profile(prod):
    if prod not in _PROF:
        _PROF[prod] = load_profile(OUT_DIR / "twin" / f"profile_{prod}.npz")
    return _PROF[prod]


def simulate(theta: dict, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    theta = dict(theta)
    pm = theta.pop("pm_interval", None)                                 # 벤트 v2
    lots, gas, gas_only, near, startup, anyd, in_w_bad, in_w_good, n_bad, n_good = [], 0, 0, 0, 0, 0, 0, 0, 0, 0
    for prod in ("CN7", "RG3"):
        p = replace(T.Params(), profile=profile(prod), order_rate=ORDER_RATE, **theta)
        V, since_pm = (rng.uniform(0, p.vent_rate * pm), rng.uniform(0, pm)) if pm else (None, 0)
        for _ in range(N_DAYS):
            d = T.generate_day(rng, p)
            if pm:                                                          # 며칠 누적, 정비 주기마다 초기화
                if since_pm >= pm:
                    V, since_pm = 0.0, 0
                d.v0 = V
                V += p.vent_rate * len(d.X); since_pm += len(d.X)
            D = run_day(d, {})["_defect"]
            a = D.any(1)
            short = D[:, 1] | D[:, 2]
            g_only = D[:, 0] & ~short
            gas += int((D[:, 0] & a).sum()); startup += int(D[:, 3].sum()); anyd += int(a.sum())
            for s in np.unique(d.session):
                ix = np.where(d.session == s)[0]
                sh = np.where(short[ix])[0]
                nearm = np.zeros(len(ix), bool)
                for j in sh:
                    nearm[max(0, j - 10):j + 11] = True
                gas_only += int(g_only[ix].sum()); near += int((g_only[ix] & nearm).sum())
            w = d.since < 50
            in_w_bad += int((a & w).sum()); n_bad += int(a.sum()); in_w_good += int((~a & w).sum()); n_good += int((~a).sum())
            lot = np.cumsum(d.order.astype(int))
            for l in np.unique(lot):
                m = lot == l
                if m.sum() >= 50:
                    lots.append((int(a[m].sum()), int(m.sum()), d.rh))
    L = pd.DataFrame(lots, columns=["bad", "n", "rh"])
    out = {"log_lot_rate": float(np.log(max(np.median(L["bad"] / L["n"]), 1e-4))),
           "gas_share": gas / max(anyd, 1), "startup_share": startup / max(anyd, 1), "gas_near_short": near / max(gas_only, 1)}
    pb, pg = in_w_bad / max(n_bad, 1), in_w_good / max(n_good, 1)
    out["log_order_or"] = float(np.log(max(pb, 1e-4) / max(1 - pb, 1e-4)) - np.log(pg / (1 - pg)))
    try:
        r = sm.GLM(L["bad"], sm.add_constant(L[["rh"]]), family=sm.families.Poisson(), offset=np.log(L["n"])).fit()
        out["log_rh_rr"] = float(r.params["rh"])
    except Exception:
        out["log_rh_rr"] = np.nan
    out["defects_per_1000"] = 1000 * anyd / (2 * N_DAYS * T.Params().shots_per_day)
    return out


def _job(args):
    i, theta, seed = args
    return {"set": i, **theta, **simulate(theta, seed)}


def main():
    global OUT
    import sys
    from twin.priors import sample_v2, PRIORS_V2
    v2 = "--v2" in sys.argv
    if v2:
        OUT = OUT_DIR / "twin" / "v2"; OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    sets = sample_v2(rng, N_SETS) if v2 else sample(rng, N_SETS)
    pri = PRIORS_V2 if v2 else PRIORS
    with ProcessPoolExecutor(8) as ex:
        pilot = list(ex.map(_job, [(i, sets[i], SEED + 100 + r) for i in range(6) for r in range(4)]))
        P = pd.DataFrame(pilot)
        sim_sd = {k: float(P.groupby("set")[k].std().median()) for k in TARGETS}
        print("시뮬레이션 SD (예비):", {k: round(v, 3) for k, v in sim_sd.items()}, flush=True)
        rows = list(ex.map(_job, [(i, th, SEED + i) for i, th in enumerate(sets)], chunksize=4))
    A = pd.DataFrame(rows)
    for k, (obs, so, md) in TARGETS.items():
        A[f"I_{k}"] = (A[k] - obs).abs() / np.sqrt(so ** 2 + md ** 2 + sim_sd[k] ** 2)
    icols = [f"I_{k}" for k in TARGETS]
    A["I_max"] = A[icols].max(1)
    A["accepted"] = A["I_max"] < 3
    A.to_csv(OUT / "hm_all.csv", index=False)
    acc = A[A["accepted"]]
    acc.to_csv(OUT / "hm_accepted.csv", index=False)
    print(f"타당한 세트: {len(acc)}/{len(A)}")
    print("목표별 통과율:", {k: round(float((A[f'I_{k}'] < 3).mean()), 2) for k in TARGETS})
    rows = []
    for name, (kind, lo, hi) in pri.items():
        q = acc[name].quantile([0.05, 0.5, 0.95]) if len(acc) else pd.Series([np.nan] * 3)
        rows.append({"parameter": name, "prior": f"{lo:.4g}~{hi:.4g} ({kind})", "accepted_5%": q.iloc[0], "median": q.iloc[1], "accepted_95%": q.iloc[2]})
    S = pd.DataFrame(rows)
    S.to_csv(OUT / "hm_summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(S.to_string(index=False))
    print("타당한 세트의 요약통계 (중앙값):", acc[list(TARGETS) + ["defects_per_1000"]].median().round(3).to_dict())
    print("목표:", {k: round(v[0], 3) for k, v in TARGETS.items()})


if __name__ == "__main__":
    main()
