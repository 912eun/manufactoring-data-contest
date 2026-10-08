"""로트 불량률 분포: 실측(KAMP 원본 다른 제품) vs 가상 사출기. python -m src.simulator.lot_dispersion

설정 (2026-10-07, 결과 보기 전 고정)
  실측: unlabeled_data.csv 전 설비, 로트 = 설비|계획일|일련번호|부품명, 50샷 이상, ERR ≤ 샷 수(초과는 기록 오류로 제외), CN7·RG3 제외
        제품(부품명에서 LH/RH 제거)별 10로트 이상인 제품만. 지표는 제품 안에서 계산해 제품 간 중앙값:
          (1) 불량 0 로트 비율 (2) 로그 불량률 SD: log((ERR + 0.5) / n) (3) 불량률 중앙값 (4) 과분산 = 분산 / Poisson 기대 분산
  가상: 벤트 v2 history matching 통과 세트 중 30개 무작위, 세트마다 CN7·RG3 프로필 각 60일 연속(벤트 이어 감, 정비 초기화)
        → 실측 로트 크기 분포에서 크기를 뽑아 연속 샷을 로트로 자름 → 같은 지표
결과: outputs/simulator/lot_dispersion.csv
"""
import numpy as np
import pandas as pd
from dataclasses import replace

from src.config import OUT_DIR, SEED
from src.loading import read_raw
from src.simulator import mechanism as T
from src.simulator.day import run_day
from src.simulator.priors import PRIORS
from src.simulator.profile import load as load_profile


def real_lots():
    u = read_raw("unlabeled_data.csv")
    u = u[u["Cycle_Time"] > 0]
    u["product"] = u["PART_NAME"].str.replace(r"[ ,]*\b(LH|RH)\b.*$", "", regex=True).str.strip()
    u["lot"] = u["EQUIP_NAME"] + "|" + u["PART_FACT_PLAN_DATE"].astype(str) + "|" + u["PART_FACT_SERIAL"].astype(str) + "|" + u["PART_NAME"]
    L = u.groupby("lot").agg(n=("TimeStamp", "size"), err=("ERR_FACT_QTY", "first"), product=("product", "first")).reset_index()
    L = L[L["err"].notna() & (L["n"] >= 50) & (L["err"] <= L["n"]) & ~L["product"].str[:3].isin(["CN7", "RG3"])]
    return L


def stats(L, by="product", min_lots=10):
    rows = []
    for p, g in L.groupby(by):
        if len(g) < min_lots:
            continue
        rate = g["err"] / g["n"]
        pbar = g["err"].sum() / g["n"].sum()
        exp_var = (g["n"] * pbar * (1 - pbar)).mean()
        rows.append({"group": p, "lots": len(g), "zero_frac": float((g["err"] == 0).mean()),
                     "lograte_sd": float(np.log((g["err"] + 0.5) / g["n"]).std()), "rate_median": float(rate.median()),
                     "overdisp": float(g["err"].var() / max(exp_var, 1e-9))})
    return pd.DataFrame(rows)


def sim_lots(theta, prod, sizes, rng, days=60):
    th = dict(theta); pm = th.pop("pm_interval")
    p = replace(T.Params(), profile=load_profile(OUT_DIR / "simulator" / f"profile_{prod}.npz"), order_rate=0.005, **th)
    V, since = rng.uniform(0, p.vent_rate * pm), rng.uniform(0, pm)
    defect = []
    for _ in range(days):
        d = T.generate_day(rng, p)
        if since >= pm:
            V, since = 0.0, 0
        d.v0 = V
        defect.append(run_day(d, {})["_defect"].any(1))
        V += p.vent_rate * len(d.X); since += len(d.X)
    a = np.concatenate(defect)
    out, i = [], 0
    while True:
        n = int(rng.choice(sizes))
        if i + n > len(a):
            break
        out.append((n, int(a[i:i + n].sum()))); i += n
    return out


def main():
    L = real_lots()
    R = stats(L)
    print(f"실측: 로트 {len(L)}개, 제품 {len(R)}개 (10로트 이상)")
    rng = np.random.default_rng(SEED)
    H = pd.read_csv(OUT_DIR / "simulator" / "v2" / "hm_accepted.csv")
    sets = H.sample(30, random_state=SEED)[list(PRIORS) + ["pm_interval"]].to_dict("records")
    rows = []
    for k, th in enumerate(sets):
        for prod in ("CN7", "RG3"):
            for n, e in sim_lots(th, prod, L["n"].to_numpy(), rng):
                rows.append({"group": f"{k}-{prod}", "n": n, "err": e})
    S = stats(pd.DataFrame(rows), by="group")
    t = pd.DataFrame({"실측 (제품별 중앙값)": R[["zero_frac", "lograte_sd", "rate_median", "overdisp"]].median(),
                      "실측 25%": R[["zero_frac", "lograte_sd", "rate_median", "overdisp"]].quantile(0.25),
                      "실측 75%": R[["zero_frac", "lograte_sd", "rate_median", "overdisp"]].quantile(0.75),
                      "가상 (세트별 중앙값)": S[["zero_frac", "lograte_sd", "rate_median", "overdisp"]].median(),
                      "가상 25%": S[["zero_frac", "lograte_sd", "rate_median", "overdisp"]].quantile(0.25),
                      "가상 75%": S[["zero_frac", "lograte_sd", "rate_median", "overdisp"]].quantile(0.75)})
    t.to_csv(OUT_DIR / "simulator" / "lot_dispersion.csv")
    pd.set_option("display.width", 200)
    print(t.round(4).to_string())


if __name__ == "__main__":
    main()
