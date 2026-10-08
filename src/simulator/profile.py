"""실험 환경(twin) 제품 프로필: 실측 데이터에서 설정 수준·세션 간 편차·해상도·세션 길이·잔차 풀을 만든다.

python -m src.simulator.profile   →  outputs/simulator/profile_<제품>.npz  (app/data에도 복사해 대시보드에서 사용)

기준 구간 (2026-10-07 고정): 제품의 첫 라벨 샷(CN7 10/16, RG3 10/21) 이전 정제 샷 중 탐지 모델 학습 30일을 뺀 구간,
  60샷 이상 세션. 라벨 미사용. 학습 30일을 빼는 이유: 잔차 풀이 모델이 본 데이터면 시뮬레이션 경고율이 낙관적으로 나옴.
  첫 라벨 이후는 학습에 쓰지 않는다.
  median      : 변수별 중앙값
  session_sd  : 세션 중앙값의 표준편차 (세션 간 설정 수준 변동)
  res         : 기록 해상도 (world.data.resolution과 같은 계산)
  session_*   : 세션 길이(20샷 이상) 로그정규 중앙값·σ
  resid       : 세션 중앙값 대비 잔차 (샷 × 24, 세션 순서 유지), remain = 그 샷부터 같은 세션이 남은 샷 수
"""
import numpy as np
import pandas as pd

from src.config import OUT_DIR
from .mechanism import FEATS

BLOCK, MIN_SESS = 30, 60


def resolution(x: np.ndarray) -> float:
    u = np.unique(np.round(x[np.isfinite(x)], 6))
    d = np.diff(u)
    d = d[d > 0]
    return float(d.min()) if len(d) else 1.0


def build(prod: str, shots: pd.DataFrame) -> dict:
    from src.simulator.detectors import sessions_of
    first = shots.loc[(shots["product"] == prod) & shots["y"].notna(), "ts"].min()
    from src.simulator.detectors import TRAIN_DAYS
    g = shots[(shots["product"] == prod) & (shots["ts"] < first - pd.Timedelta(days=TRAIN_DAYS))].sort_values("ts").reset_index(drop=True)
    g["session"] = sessions_of(g["ts"])
    size = g.groupby("session")["ts"].transform("size")
    lens = g.groupby("session").size()
    lens = lens[lens >= 20]
    g = g[size >= MIN_SESS].reset_index(drop=True)
    X = g[FEATS].to_numpy(float)
    smed = g.groupby("session")[FEATS].transform("median").to_numpy(float)
    resid = X - smed
    sess = g["session"].to_numpy()
    pos = g.groupby("session").cumcount().to_numpy()
    remain = g.groupby("session")["ts"].transform("size").to_numpy() - pos
    return {"median": np.median(X, 0), "session_sd": g.groupby("session")[FEATS].median().std().fillna(0).to_numpy(),
            "res": np.array([resolution(X[:, j]) for j in range(len(FEATS))]),
            "session_median": float(np.exp(np.log(lens).median())), "session_sigma": float(np.log(lens).std()),
            "resid": resid.astype(np.float32), "remain": remain.astype(np.int32), "block": BLOCK,
            "ref_end": str(first), "ref_shots": len(g), "ref_sessions": int(len(np.unique(sess)))}


def save(pr: dict, path):
    np.savez_compressed(path, **{k: np.asarray(v) for k, v in pr.items()})


def load(path) -> dict:
    z = np.load(path, allow_pickle=False)
    pr = {k: z[k] for k in z.files}
    for k in ("session_median", "session_sigma", "block", "ref_shots", "ref_sessions"):
        pr[k] = pr[k].item()
    return pr


def main():
    from src.simulator.real_eval import shot_stream
    s = shot_stream()
    out = OUT_DIR / "simulator"
    out.mkdir(parents=True, exist_ok=True)
    for p in ("CN7", "RG3"):
        pr = build(p, s)
        save(pr, out / f"profile_{p}.npz")
        print(f"{p}: 기준 ~{pr['ref_end'][:10]}, 샷 {pr['ref_shots']:,}, 세션 {pr['ref_sessions']}, "
              f"세션 길이 중앙값 {pr['session_median']:.0f} (σ {pr['session_sigma']:.2f})")


if __name__ == "__main__":
    main()
