"""공정값 밖 요인: 습도와 로트 불량 (보고서 4.1③, 4.2.1 외부 요인). python -m src.world.lot_risk

설정 (2026-10-04, 결과 보기 전 고정)
  데이터: KAMP 원본의 다른 제품 로트(50샷 이상, CN7·RG3 제외), 로트 불량 수 = 현장 기록 ERR(로트 샷 수로 상한)
  기상  : 울산 시간별 상대습도(Open-Meteo 재분석, world.factors build), 학습 분할 기준 z → 로트 평균
  모델  : Poisson 회귀  불량 수 ~ 제품 + 상대습도 z [+ 제품 안 시간 순위], offset log(샷 수)
          습도 1 표준편차당 상대위험 RR, 로트 부트스트랩 500회 95% 구간
결과: outputs/factors/humidity_lot_risk.csv
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm

from src.config import SEED
from src.config import OUT_DIR
from .model import OUT

FOUT = OUT_DIR / "factors"


def lot_risk(rng):
    FOUT.mkdir(parents=True, exist_ok=True)
    sh = pd.read_parquet(OUT / "shots.parquet", columns=["stream", "product", "ts", "lot", "err"])
    f = pd.read_parquet(OUT / "factors.parquet", columns=["rh"])
    d = pd.concat([sh, f], axis=1)
    d = d[~d["stream"].str.startswith("OURS") & d["err"].notna()]
    L = d.groupby(["product", "lot"]).agg(n=("err", "size"), err=("err", "first"), rh=("rh", "mean"), t=("ts", "median")).reset_index()
    L = L[L["n"] >= 50].reset_index(drop=True)
    L["err"] = L["err"].clip(upper=L["n"])
    L["t_rank"] = L.groupby("product")["t"].rank(pct=True) - 0.5

    def fit(df, trend):
        X = pd.get_dummies(df["product"], drop_first=True, dtype=float)
        X["rh"] = df["rh"]
        if trend:
            X["t_rank"] = df["t_rank"]
        X = sm.add_constant(X)
        r = sm.GLM(df["err"], X, family=sm.families.Poisson(), offset=np.log(df["n"])).fit()
        return float(np.exp(r.params["rh"])), float(r.pearson_chi2 / r.df_resid)

    rows = []
    for trend in (False, True):
        rr, disp = fit(L, trend)
        boot = []
        for _ in range(500):
            idx = rng.integers(len(L), size=len(L))
            try:
                boot.append(fit(L.iloc[idx].reset_index(drop=True), trend)[0])
            except Exception:
                pass
        lo, hi = np.percentile(boot, [2.5, 97.5])
        rows.append({"model": "제품 + 습도" + (" + 시간 순위" if trend else ""), "lots": len(L), "products": L["product"].nunique(),
                     "RR_per_1SD_rh": rr, "CI95": f"{lo:.3f}~{hi:.3f}", "overdispersion": disp, "use": lo > 1})
    t = pd.DataFrame(rows)
    t.to_csv(FOUT / "humidity_lot_risk.csv", index=False)
    print("[B] 로트 위험 모듈 (습도 1 표준편차당 불량 상대위험)"); print(t.round(3).to_string(index=False))
    return float(t.loc[1, "RR_per_1SD_rh"]) if bool(t.loc[1, "use"]) else 1.0


if __name__ == "__main__":
    lot_risk(np.random.default_rng(SEED))
