"""가상 사출기 불량 메커니즘 파라미터의 history matching. python -m src.simulator.history_match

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
--v5: v4b + 공통 원인 k_share (twin/priors.PRIORS_V5). 결과 outputs/simulator/v5/ (HM_LOTDEF=order)
--v4b: v4와 같되 로트 = 시뮬레이터 생산지시 구간(100~400샷), 목표 = 크기 맞춘 실측(TARGETS_V4B). 결과 outputs/simulator/v4b/
--v4: v3 + 에피소드 최대 길이·수분 구간 길이 자유 + 가스 묶임 목표(twin/priors.TARGETS_V4). 결과 outputs/simulator/v4/
--v3: v2 + 로트별 불량 성향(lot_sd) + 로트 분포 목표 3개(twin/priors.TARGETS_V3). 로트 = 연속 샷을 실측 로트 크기 분포로 자름. 결과 outputs/simulator/v3/
--v2: 벤트 v2 (며칠 누적 + 정비 초기화, twin/priors.PRIORS_V2). 결과는 outputs/simulator/v2/
결과: outputs/simulator/hm_all.csv, hm_accepted.csv, hm_summary.csv (wave 1 결과는 outputs/simulator/wave1/)
"""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np
import pandas as pd
import statsmodels.api as sm

from src.config import OUT_DIR, SEED
from src.simulator import mechanism as T
from src.simulator.day import run_day
from src.simulator.priors import PRIORS, TARGETS, sample
from src.simulator.profile import load as load_profile

N_SETS, N_DAYS, ORDER_RATE = 400, 20, 0.005
import os
LOTDEF = os.environ.get("HM_LOTDEF", "order")                            # v4b는 "order" (작업 프로세스에도 전달되도록 환경변수)
OUT = OUT_DIR / "simulator"
_PROF = {}


def profile(prod):
    if prod not in _PROF:
        _PROF[prod] = load_profile(OUT_DIR / "simulator" / f"profile_{prod}.npz")
    return _PROF[prod]


def simulate(theta: dict, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    theta = dict(theta)
    pm = theta.pop("pm_interval", None)                                 # 벤트 v2
    lots, gas, gas_only, near, startup, anyd, in_w_bad, in_w_good, n_bad, n_good = [], 0, 0, 0, 0, 0, 0, 0, 0, 0
    seq = {}
    clus = []
    olots = {}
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
            seq.setdefault(prod, []).append(a)
            lid = np.cumsum(d.order)                                    # 생산지시 구간 (하루 시작도 새 구간)
            for l_ in np.unique(lid):
                mm_ = lid == l_
                if 100 <= mm_.sum() <= 400:
                    olots.setdefault(prod, []).append((int(mm_.sum()), int(a[mm_].sum())))
            g = D[:, 0]                                                 # 가스 묶음 (같은 세션, 10샷 이내 연결)
            for ss_ in np.unique(d.session):
                idx = np.where(g & (d.session == ss_))[0]
                if len(idx):
                    br = np.r_[0, np.where(np.diff(idx) > 10)[0] + 1, len(idx)]
                    for a0, b0 in zip(br[:-1], br[1:]):
                        clus.append(b0 - a0)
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
    if theta.get("lot_sd") is not None or "_v3" in globals():
        pass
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
    # 로트 분포 (v3·v4: 실측 로트 크기로 자름 / v4b: 생산지시 구간 100~400샷). 제품별 계산 후 평균
    zf, lsd, od = [], [], []
    for prod, arrs in seq.items():
        if LOTDEF == "order":                                           # 최종 구성: 생산지시 구간 100~400샷
            cnt = olots.get(prod, [])
        else:                                                           # 이전 정의(실측 로트 크기로 자름)는 실측 크기 파일이 필요
            sizes = np.load(OUT_DIR / "simulator" / "real_lot_sizes.npy")
            a = np.concatenate(arrs); i = 0; cnt = []
            while True:
                n = int(rng.choice(sizes))
                if i + n > len(a):
                    break
                cnt.append((n, int(a[i:i + n].sum()))); i += n
        if len(cnt) >= 5:
            c = np.array(cnt, float); pbar = c[:, 1].sum() / c[:, 0].sum()
            zf.append((c[:, 1] == 0).mean()); lsd.append(np.log((c[:, 1] + 0.5) / c[:, 0]).std(ddof=1))
            od.append(c[:, 1].var(ddof=1) / max((c[:, 0] * pbar * (1 - pbar)).mean(), 1e-9))
            out.setdefault("_lot_median", []).append(float(np.median(c[:, 1] / c[:, 0])))
    c_ = np.array(clus)
    out["gas_clustered"] = float(c_[c_ >= 3].sum() / c_.sum()) if c_.sum() else np.nan
    out["zero_frac"] = float(np.mean(zf)) if zf else np.nan
    out["lot_lograte_sd"] = float(np.mean(lsd)) if lsd else np.nan
    out["log_overdisp"] = float(np.log(max(np.mean(od), 1e-3))) if od else np.nan
    if "_lot_median" in out:
        out["log_lot_rate_cut"] = float(np.log(max(np.mean(out.pop("_lot_median")), 1e-4)))
    return out


def _job(args):
    i, theta, seed = args
    return {"set": i, **theta, **simulate(theta, seed)}


def main():
    global OUT
    import sys
    from src.simulator.priors import sample_v2, sample_v3, sample_v4, PRIORS_V2, PRIORS_V3, PRIORS_V4, TARGETS_V3, TARGETS_V4, TARGETS_V4B
    global TARGETS
    v5 = v4b = v4 = v3 = v2 = True                                     # 보고서 최종 구성 (history matching v5)
    if v2:
        OUT = OUT_DIR / "simulator" / ("v5" if v5 else "v4b" if v4b else ("v4" if v4 else ("v3" if v3 else "v2"))); OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    from src.simulator.priors import sample_v5, PRIORS_V5
    sets = sample_v5(rng, N_SETS) if v5 else sample_v4(rng, N_SETS) if v4 else (sample_v3(rng, N_SETS) if v3 else (sample_v2(rng, N_SETS) if v2 else sample(rng, N_SETS)))
    pri = PRIORS_V5 if v5 else PRIORS_V4 if v4 else (PRIORS_V3 if v3 else (PRIORS_V2 if v2 else PRIORS))
    if v3:
        TARGETS = TARGETS_V4B if v4b else (TARGETS_V4 if v4 else TARGETS_V3)
    with ProcessPoolExecutor(8) as ex:
        pilot = list(ex.map(_job, [(i, sets[i], SEED + 100 + r) for i in range(6) for r in range(4)]))
        P = pd.DataFrame(pilot)
        if v3:                                                          # 로트 불량률 중앙값은 실측과 같은 방식(로트 크기로 자른 값)으로
            P["log_lot_rate"] = P["log_lot_rate_cut"]
        sim_sd = {k: float(P.groupby("set")[k].std().median()) for k in TARGETS}
        print("시뮬레이션 SD (예비):", {k: round(v, 3) for k, v in sim_sd.items()}, flush=True)
        rows = list(ex.map(_job, [(i, th, SEED + i) for i, th in enumerate(sets)], chunksize=4))
    A = pd.DataFrame(rows)
    if v3:
        A["log_lot_rate"] = A["log_lot_rate_cut"]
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
