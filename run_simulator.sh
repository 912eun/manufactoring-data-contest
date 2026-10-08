#!/usr/bin/env bash
# 보고서 제4장(가상 사출기·모델 적용·센서·운영 정책) 재현. 결과 위치와 보고서 절 대응은 docs/10_simulator.md
# 사용: bash run_simulator.sh            (학습된 월드 모델·history matching 결과가 outputs/에 있으면 재사용)
#       FULL=1 bash run_simulator.sh     (월드 모델 학습·history matching까지 처음부터, 노트북 기준 수 시간)
# 난수 시드는 각 스크립트 안에 고정(src.config.SEED, world.v9.SEED, 판정 표본 seed 2026).
set -euo pipefail
cd "$(dirname "$0")"
RUN="python"
command -v caffeinate >/dev/null && RUN="caffeinate -i python"

# 0. 팀 공통 전처리·분할 (제1장)
[ -f outputs/data/labeled_shots.parquet ] || $RUN run_preprocess.py
[ -f outputs/splits/shots.csv ] || $RUN run_splits.py

# 1. 공정 흐름 통합 + 정상 공정값 월드 모델 v10 (4.2.1)
if [ "${FULL:-0}" = 1 ] || [ ! -f outputs/world/v10/ckpt/iter_2000.pt ]; then
  $RUN -m world.data                    # 같은 공장 사출기 13대 + CN7·RG3 샷 흐름
  $RUN -m world.factors                 # 기상·시각·운영 요소 (습도 z)
  $RUN -m world.model train             # 초기 월드 모델 (급변 임계 계산용, world.factors2가 사용)
  $RUN -m world.v10 train               # 월드 모델 v10
  $RUN -m world.v10 split               # 체크포인트 반분 선택 (A 절반 선택 → B 절반 판정)
fi
$RUN -m world.jumps2                    # 현실성: 처음 보는 설비의 흔들림·구분 점수·급변 건수 (4.2.3)

# 2. 공정값 밖 요인 (4.1③)
$RUN -m world.factors2                  # 생산지시 교체 직후 50샷에 급변 42%
$RUN -m world.lot_risk                  # 습도 1SD당 로트 불량 RR 1.30
$RUN -m bench.physics monthout          # 물리식 회귀: 충전 시간–사출속도 (달 제외 외삽)

# 3. 불량 메커니즘 + history matching (4.2.2) + 현실성 (4.2.3)
[ -f outputs/twin/profile_CN7.npz ] || $RUN -m twin.profile
if [ "${FULL:-0}" = 1 ] || [ ! -f outputs/twin/v5/hm_accepted.csv ]; then
  HM_LOTDEF=order $RUN -m bench.history_match --v5
fi
$RUN -m analysis.lot_dispersion         # 가상 로트 불량률 분포 vs 실측
$RUN -m bench.physics world             # 생성 공정값의 물리 관계 일치

# 4. 가상 환경에서의 모델 적용 (4.3)
$RUN -m bench.wm_lab --days=150 --models=final_sim_clean,final_deploy,final_ae,iforest,speed_rule,physics_ad   # 4.3.2·4.5.1
$RUN -m bench.wm_recall --days=150 --models=final_sim_clean,final_deploy --tag=simae                         # 4.3.2 Recall@검사비율
$RUN -m bench.run all --models=final_ae,final_sim_clean                     # 4.3.3 실측 오경보·실제 불량·실측 세션 고장 주입
$RUN -m bench.run falsealarm --models=physics_ad --tag=phys                 # 4.1③ 물리식 모델의 가스 경고
$RUN -m bench.regime                                                        # 4.3.4 설정 구간 의존성

# 5. 센서 추가 설치 (4.4)
$RUN -m bench.sim_dataset               # 가상 라벨 데이터 (학습 200일·검증 60일)
$RUN -m bench.sim_model                 # 입력별 불량 예측 모델 (CatBoost)
$RUN -m bench.sensor_sensitivity        # 센서 측정 방식·정밀도 민감도

# 6. 경보 운영 규칙 (4.5.2)
$RUN -m bench.wm_lab --conditions --days=30   # 세션 중간 설정 변경 직후 경보

echo "완료: outputs/bench/, outputs/sim_model/, outputs/world/ (docs/10_simulator.md 참고)"
