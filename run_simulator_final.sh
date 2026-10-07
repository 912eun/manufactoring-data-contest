#!/usr/bin/env bash
# 시뮬레이터(시험장) 최종 구성 재현: 월드 모델 v10 + 벤트 v2 + history matching v5 + 팀 최종 모델(final_ae).
# 사용: bash run_simulator_final.sh            (학습된 월드 모델·HM 결과가 outputs/에 있으면 재사용)
#       FULL=1 bash run_simulator_final.sh     (월드 모델 학습·HM까지 처음부터, 노트북 기준 수 시간)
# 난수 시드는 각 스크립트 안에 고정(src.config.SEED, world.v9.SEED, jumps2 판정 표본 seed 2026).
set -euo pipefail
cd "$(dirname "$0")"
RUN="python"
command -v caffeinate >/dev/null && RUN="caffeinate -i python"

# 0. 레포 전처리 (팀 공통)
[ -f outputs/data/labeled_shots.parquet ] || $RUN run_preprocess.py

# 1. 공정 흐름 통합 + 월드 모델 v10 (다른 설비로 학습, 처음 보는 설비에서 반분 판정)
if [ "${FULL:-0}" = 1 ] || [ ! -f outputs/world/v10/ckpt/iter_2000.pt ]; then
  $RUN -m world.data
  $RUN -m world.factors build            # 기상·시각·운영 요소 (습도 z)
  $RUN -m world.v10 train
  $RUN -m world.v10 split                # 반분 선택·판정 → outputs/world/v10/split_select.csv
fi
# 1-1. 공정값 밖 요소 검정 (docs/09_world_model_and_factors.md): 생산지시 교체 후 급변 집중, 다른 제품 로트의 습도 상대위험
[ -f outputs/world/model.pt ] || $RUN -m world.model train   # 급변 임계 계산용 기본 월드 모델 (factors2가 사용)
$RUN -m world.factors2                   # 생산지시 교체·체류·설정 변경·공장 공통·휴일
$RUN -m world.pipeline_sim risk          # 로트 Poisson 회귀: 습도 1SD당 불량 RR (1.30, 95% 1.06~1.63)

$RUN -m world.jumps2 dev                 # 고정 판정 표본 현실성 (outputs/world/jumps/)

# 2. 불량 메커니즘: 제품 프로필 + history matching v5 (벤트 v2, 로트 성향, 공통 원인)
[ -f outputs/twin/profile_CN7.npz ] || $RUN -m twin.profile
if [ "${FULL:-0}" = 1 ] || [ ! -f outputs/twin/v5/hm_accepted.csv ]; then
  HM_LOTDEF=order $RUN -m bench.history_match --v5
fi
$RUN -m analysis.lot_dispersion

# 3. 최종 모델 연결 (bench/detectors.py REGISTRY["final_ae"], 학습 결과 outputs/bench/final_ae_*.pt 캐시)
$RUN -m bench.run all --models=ae,final_ae,iforest,speed_rule      # 실측 오경보(E1)·실측 세션 주입(E2)
$RUN -m bench.wm_lab --days=150 --v5                                # 시험장: 유형별 검출, 정책 P0~P4, ARL0
$RUN -m bench.wm_recall --days=150                                  # 시험장 Recall@검사비율 (팀 주지표 정의)
$RUN -m analysis.trace_validation --v5                              # 운영 기록 기반 예측 검증
$RUN -m bench.sim_dataset                                           # 가상 라벨 데이터셋 (학습 200일·검증 60일)
$RUN -m bench.sim_model                                             # 가상 데이터 학습 불량 예측 모델 + 센서 설치 효과
$RUN -m bench.sensor_sensitivity                                    # 센서 반응 가정 민감도
$RUN -m bench.morris --v5                                           # 전역 민감도 (최종 구성, 수 시간)

# 4. 대시보드 데이터
$RUN -m bench.wm_lab --export
$RUN app/export_data.py
echo "완료: outputs/bench/wm_v5_*.csv, e1_*.csv, e2_inject.csv → app/data"
