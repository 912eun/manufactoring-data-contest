"""보고서 4.2~4.5: 가상 사출기와 현장 활용. python run_simulator.py [--step 이름 ...] [--recalibrate]
(run_preprocess.py, run_splits.py, run_world.py 결과를 읽음. 보고서 절별 결과 파일: docs/10_simulator.md)

단계 (기본: 전부 순서대로)
  calibrate  4.2.2 제품 프로필 + history matching (사전 400조합 → 실측과 모순 없는 156조합)   outputs/simulator/v5/
             + 로트 불량률 분포의 보정 목표 재현                                           lot_dispersion.csv
             이미 결과가 있으면 history matching은 건너뜀 (--recalibrate이면 다시, 8코어 약 1시간)
  realism    4.2.3 생성 공정값의 물리 관계 (보정에 쓰지 않은 지표)                         physics_world.csv
  testbed    4.3.2·4.5.1 가상 150일: 유형별 검출·ARL0·검사 정책 P0~P4                     wm_v5_{models,arl,gain,policies}.csv
  recall     4.3.2 가상 150일 Recall@검사비율                                              simae_wm_recall*.csv
  transfer   4.3.3 실측 평가(양품 오경보·실제 불량·실측 세션 고장 주입), 4.1③ 물리식 모델 가스 경고   e1_*.csv, e2_inject.csv, phys_e1_*.csv
  regime     4.3.4 설정 구간 의존성                                                        regime_check.csv
  sensors    4.4 가상 라벨 데이터 → 입력별 불량 예측 모델 → 센서 측정 방식·정밀도 민감도    sim_data/, sim_model/
  rules      4.5.2 세션 중간 설정 변경 직후 경보                                          wm_v5_conditions.csv
결과 위치: outputs/simulator/
"""
import argparse

from src.config import OUT_DIR

OUT = OUT_DIR / "simulator"
STEPS = ["calibrate", "realism", "testbed", "recall", "transfer", "regime", "sensors", "rules"]
TESTBED_MODELS = ["final_sim_clean", "final_deploy", "final_ae", "iforest", "speed_rule", "physics_ad"]


def calibrate(recalibrate: bool) -> None:
    from src.simulator import history_match, profile
    if recalibrate or not (OUT / "profile_CN7.npz").exists():
        profile.main()
    if recalibrate or not (OUT / "v5" / "hm_accepted.csv").exists():
        history_match.main()
    from src.simulator import lot_dispersion
    lot_dispersion.main()                                             # 보정 목표 재현 (검증 아님)


def realism() -> None:
    from src.simulator import physics
    physics.world_check()


def testbed() -> None:
    from src.simulator import testbed as T
    T.main(n_days=150, names=TESTBED_MODELS)


def recall() -> None:
    from src.simulator import testbed_recall
    testbed_recall.main(n_days=150, names=["final_sim_clean", "final_deploy"], tag="simae")


def transfer() -> None:
    from src.simulator import real_eval
    real_eval.main("all", ["final_ae", "final_sim_clean"])           # 학습 밖 세션 표본은 비교 모델 묶음으로 정해짐 → 보고서와 같은 묶음
    real_eval.main("falsealarm", ["physics_ad"], tag="phys")


def regime() -> None:
    from src.simulator import regime as R
    R.main()


def sensors() -> None:
    from src.simulator import sensor_sensitivity, sim_dataset, sim_model
    sim_dataset.main()
    sim_model.main()
    sensor_sensitivity.main()


def rules() -> None:
    from src.simulator import testbed as T
    T.conditions(n_days=30)


def main(steps=None, recalibrate: bool = False) -> None:
    steps = steps or STEPS
    for s in steps:
        print(f"\n===== {s} =====", flush=True)
        calibrate(recalibrate) if s == "calibrate" else globals()[s]()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="보고서 4.2~4.5 가상 사출기 (단계별 결과: docs/10_simulator.md)")
    ap.add_argument("--step", action="append", choices=STEPS, help="실행할 단계. 여러 번 줄 수 있음 (기본: 전부 순서대로)")
    ap.add_argument("--recalibrate", action="store_true", help="결과가 있어도 제품 프로필·history matching을 다시 계산")
    args = ap.parse_args()
    main(args.step, args.recalibrate)
