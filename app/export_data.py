"""대시보드 데이터 내보내기 (torch·원본 데이터 없이 앱이 돌도록). python -m app.export_data  (먼저 bench.sim gate, bench.run, bench.twin)

app/data/ 에 쓰는 것
  timeline.csv.gz        : bench.twin.timeline() (실측 흐름: 시각·세션·생산지시·습도z·24변수·라벨)
  train_<제품>.csv.gz    : 탐지 모델 기본 학습 데이터 (첫 라벨 직전 30일 비라벨)
  *.csv                  : 시험 결과 표 (outputs/bench)
"""
import shutil
from pathlib import Path

from bench import detectors as det
from bench.twin import timeline
from src.config import FEATS, OUT_DIR

D = Path(__file__).parent / "data"


def main():
    D.mkdir(exist_ok=True)
    tl = timeline()
    tl[["product", "ts", "session", "lot", "rh", "y", "reason"] + FEATS].to_csv(D / "timeline.csv.gz", index=False)
    for p in ("CN7", "RG3"):
        det.train_window(p)[["ts"] + FEATS].to_csv(D / f"train_{p}.csv.gz", index=False)
    for f in ("sim_gate.csv", "e1_falsealarm.csv", "e1_by_reason.csv", "e2_inject.csv", "twin_policy.csv", "twin_gain.csv"):
        shutil.copy(OUT_DIR / "bench" / f, D / f)
    for f in sorted(D.iterdir()):
        print(f"{f.name:28s} {f.stat().st_size / 1024:8.0f} KB")


if __name__ == "__main__":
    main()
