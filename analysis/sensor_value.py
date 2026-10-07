"""추가 센서(캐비티 압력)의 가치를 실측으로 확인: scatimdata dataset2 (Bogedale et al. 2023, Polymers 15(4):978, CC BY 4.0). python -m analysis.sensor_value

설정 (2026-10-07, 결과 보기 전 고정)
  데이터: dataset2 829사이클, 실험 15·20(재료 수분 0.104·0.111%), 23(금형 온도 70/80/90°C × 재료 로트 1/2)
  특징 M  : 사출기 요약값 — cycle_time, Max. Spritzdruck, Umschaltspritzdruck, staudruck_ist, einspritzzeit, Massepolster, dosierzeit, werkzeugheizkreis_1
  특징 M+C: M + 캐비티 압력 — 구간 적분(state 1·2·8), 곡선 최대값, 최대 도달 시각(샘플)
  (a) 품질 예측: 실험마다 weight, GE-GE002*, GERADEHEIT-L*, PT-PT002L*를 Ridge(표준화, α=1)와 그래디언트 부스팅으로.
      시간순 연속 5구간 교차검증(무작위 섞기 없음), R² 평균. M 대비 M+C의 R² 향상 보고
  (b) 재료 로트 가시성: 실험 23, 금형 온도별로 로트 1 vs 2를 로지스틱 회귀(표준화)로 구분 — 시간순 5구간 교차검증 AUC, M vs M+C
      (주의: 로트와 시간이 섞임 → 같은 금형 온도 안에서만 비교)
결과: outputs/bench/sensor_value.csv, sensor_lot.csv
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import OUT_DIR, data_file

H5 = data_file("external/scatimdata/dataset2/dynamic_data_versuch_large.h5")
M = ["cycle_time", "Max. Spritzdruck", "Umschaltspritzdruck", "staudruck_ist", "einspritzzeit", "Massepolster", "dosierzeit", "werkzeugheizkreis_1"]
CI = ["integral_idx_0_werkzeuginnendruck_ist_state_1", "integral_idx_0_werkzeuginnendruck_ist_state_2", "integral_idx_0_werkzeuginnendruck_ist_state_8"]
Y = ["weight", "GE-GE002*", "GERADEHEIT-L*", "PT-PT002L*"]


def load():
    s = pd.read_hdf(H5, "scalars")
    c = pd.read_hdf(H5, "Werkzeuginnendruck")
    curves = {int(k.split("_")[-1]): c[k].to_numpy() for k in c.columns if k != "time"}
    s["cav_peak"] = s["cycle_counter"].map(lambda k: np.nanmax(curves[k]) if k in curves else np.nan)
    s["cav_tpeak"] = s["cycle_counter"].map(lambda k: float(np.nanargmax(curves[k])) if k in curves else np.nan)
    return s.sort_values("cycle_counter").reset_index(drop=True)


def blocked_cv(X, y, make, k=5):
    idx = np.array_split(np.arange(len(y)), k)
    pred = np.full(len(y), np.nan)
    for te in idx:
        tr = np.setdiff1d(np.arange(len(y)), te)
        m = make().fit(X[tr], y[tr])
        pred[te] = m.predict(X[te]) if not hasattr(m, "predict_proba") else m.predict_proba(X[te])[:, 1]
    return pred


def main():
    s = load()
    MC = M + CI + ["cav_peak", "cav_tpeak"]
    rows = []
    for v, g in s.groupby("Versuch"):
        for yname in Y:
            gg = g.dropna(subset=MC + [yname])
            if len(gg) < 50 or gg[yname].std() == 0:
                continue
            y = gg[yname].to_numpy(float)
            for mname, make in (("Ridge", lambda: make_pipeline(StandardScaler(), Ridge(1.0))), ("GBM", lambda: HistGradientBoostingRegressor(random_state=0))):
                r = {"실험": int(v), "품질": yname, "모델": mname, "n": len(gg)}
                for fname, cols in (("M", M), ("M+C", MC)):
                    p = blocked_cv(gg[cols].to_numpy(float), y, make)
                    r[f"R2_{fname}"] = r2_score(y, p)
                r["R2 향상"] = r["R2_M+C"] - r["R2_M"]
                rows.append(r)
    T = pd.DataFrame(rows)
    T.to_csv(OUT_DIR / "bench" / "sensor_value.csv", index=False)
    pd.set_option("display.width", 200)
    print("[(a) 품질 예측 R² (시간순 5구간 교차검증)]"); print(T.round(3).to_string(index=False))
    g = s[s["Versuch"] == 23].dropna(subset=MC + ["Charge"])
    lr = []
    for tw, b in g.groupby("Twkz"):
        y = (b["Charge"] == 2).astype(int).to_numpy()
        if y.min() == y.max():
            continue
        r = {"금형 온도": tw, "n": len(b)}
        for fname, cols in (("M", M), ("M+C", MC)):
            p = blocked_cv(b[cols].to_numpy(float), y, lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)))
            r[f"AUC_{fname}"] = roc_auc_score(y, p) if len(np.unique(y)) > 1 else np.nan
        lr.append(r)
    L = pd.DataFrame(lr); L.to_csv(OUT_DIR / "bench" / "sensor_lot.csv", index=False)
    print("[(b) 재료 로트 1 vs 2 구분 AUC (실험 23, 금형 온도별)]"); print(L.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
