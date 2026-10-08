"""대시보드 데이터 내보내기 (앱은 torch·원본 데이터 없이 돈다). python -m app.export_data
먼저: bash run_simulator_final.sh 의 앞 단계 (없는 결과 표는 건너뛰고 app/data에 이미 있는 사본을 유지)

app/data/ 에 쓰는 것
  timeline.csv.gz      : 운영(실측) 흐름. CN7·RG3 정제 샷 전체: 시각·세션·생산지시·습도 z·24변수·라벨·불량 유형·구간
                         구간 = train(탐지 모델 학습 30일) / unlabeled / interp(제공 기간 라벨) / extrap(외삽 10/27~)
  train_<제품>.csv.gz  : 탐지 모델 기본 학습 데이터 (첫 라벨 직전 30일 비라벨)
  profile_<제품>.npz   : 실험 환경(twin) 제품 프로필
  *.csv                : 검증·실험 결과 표 (outputs/bench)
"""
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from bench import detectors as det
from bench.sim import ours
from src.config import FEATS, OUT_DIR

D = Path(__file__).parent / "data"
TABLES = ("sim_gate.csv", "twin_gate.csv", "e1_falsealarm.csv", "e1_by_reason.csv", "e2_inject.csv",
          "lab_models.csv", "lab_policies.csv", "lab_policy_gain.csv", "lab_conditions.csv", "lab_robust.csv",
          "ens_models.csv", "ens_gain.csv", "ens_intensity.csv", "ens_arl.csv",
          "wm_models.csv", "wm_gain.csv", "wm_arl.csv", "wm_v5_models.csv", "wm_v5_gain.csv", "wm_v5_arl.csv", "wm_gate_summary.csv", "wm_days.csv.gz", "zenodo_effects.csv",
          "wm_abc_gain.csv", "morris.csv",
          "sensor_value.csv", "sensor_lot.csv", "trace_validation_v2.csv", "wm_v2_gain.csv",
          "trace_validation_v5.csv", "lot_dispersion.csv")


def timeline() -> pd.DataFrame:
    out = []
    for p, g in ours().groupby("product"):
        g = g.sort_values("ts").reset_index(drop=True)
        tw = det.train_window(p)
        g["period"] = np.select([g["ts"].between(tw["ts"].min(), tw["ts"].max()), g["y"].notna() & (g["ts"] >= "2020-10-27"), g["y"].notna()],
                                ["train", "extrap", "interp"], "unlabeled")
        g["session"] = det.sessions_of(g["ts"])
        g["rh"] = g["rh"].fillna(0)
        out.append(g)
    return pd.concat(out, ignore_index=True)


def causes(g: pd.DataFrame, prod: str, k: int = 3) -> pd.DataFrame:
    """경보 원인 후보: 최종 AE(배포 설정) 변수별 재구성 오차를 그 라인 전체의 변수별 중앙값 오차와 비교해 배율이 큰 변수 상위 k개와 그 비중(%, 이 샷의 정규화 오차 합 대비).
    (같은 세션 기준으로 나누면 거의 변하지 않는 변수에서 배율이 부풀어 작은 변화가 1순위가 됨.) 부호 = 평소 예상보다 높음(+)/낮음(−)."""
    d = det.load("final_deploy", prod)
    E, sgn, cols = d.var_errors(g)
    Ed = pd.DataFrame(E, columns=cols)
    base = Ed.median().clip(lower=1e-6)                                  # 그 라인 전체의 평소 오차 수준 (세션 기준은 거의 0인 변수에서 배율이 부풂)
    f = (Ed / base).to_numpy()
    share = 100 * f / f.sum(1, keepdims=True)                           # 표시용: 그 샷 이상 정도 중 각 변수의 비중 (%)
    top = np.argsort(-f, axis=1)[:, :k]
    out = g[["product", "ts"]].copy()
    for j in range(k):
        out[f"cause_{j + 1}"] = np.array(cols)[top[:, j]]
        out[f"share_{j + 1}"] = np.take_along_axis(share, top[:, [j]], 1)[:, 0].round(0)
        out[f"sign_{j + 1}"] = np.take_along_axis(sgn, top[:, [j]], 1)[:, 0].astype(int)
    return out


def main():
    D.mkdir(exist_ok=True)                                            # 기존 사본을 지우지 않음: 최종 재현 스크립트가 만들지 않는 이전 실험 표는 그대로 둠
    tl = timeline()
    tl[["product", "ts", "session", "lot", "rh", "y", "reason", "period"] + FEATS].to_csv(D / "timeline.csv.gz", index=False)
    for p in ("CN7", "RG3"):
        det.train_window(p)[["ts"] + FEATS].to_csv(D / f"train_{p}.csv.gz", index=False)
        shutil.copy(OUT_DIR / "twin" / f"profile_{p}.npz", D / f"profile_{p}.npz")
    for f in ("hm_accepted.csv", "hm_summary.csv"):
        shutil.copy(OUT_DIR / "twin" / f, D / f)
    fs, ft = [], []                                                   # 최종 AE 점수 (torch 없이 대시보드에서 보기 위해 미리 계산)
    for p, g in tl.groupby("product"):
        g = g.reset_index(drop=True)
        r = g[["product", "ts"]].copy()
        for n in ("final_deploy", "final_ae"):
            d = det.load(n, p)
            r[f"score_{n}"] = np.concatenate([d.score(b[FEATS], np.zeros(len(b), int)) for _, b in g.groupby("session", sort=False)])
            ft.append({"product": p, "model": n, "thr": d.thr})
        fs.append(r)
    pd.concat(fs).to_csv(D / "final_scores.csv.gz", index=False)
    pd.concat([causes(g.reset_index(drop=True), p) for p, g in tl.groupby("product")]).to_csv(D / "final_causes.csv.gz", index=False)
    pd.DataFrame(ft).to_csv(D / "final_thr.csv", index=False)
    for f in TABLES:
        src = OUT_DIR / "bench" / f
        if src.exists():
            shutil.copy(src, D / f)
        else:
            print(f"건너뜀 (결과 없음, 기존 사본 유지): {f}")
    for f in sorted(D.iterdir()):
        print(f"{f.name:28s} {f.stat().st_size / 1024:8.0f} KB")


if __name__ == "__main__":
    main()
