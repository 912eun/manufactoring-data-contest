# 가상 사출기와 현장 활용 — 재현 안내 (보고서 제4장)

보고서 제4장(현장 활용방안)과 제5장에서 인용한 결과를 만드는 코드와 결과 파일입니다.

```bash
python run_world.py        # 4.2 월드 모델 (체크포인트가 있으면 학습은 건너뜀, --retrain이면 다시)
python run_factors.py      # 4.1③ 공정값 밖 요인 (습도·생산지시 교체), 물리식 회귀
python run_simulator.py    # 4.2~4.5 가상 사출기 (단계별: --step calibrate|realism|testbed|recall|transfer|regime|sensors|rules)
```

## 구성

| 위치 | 내용 |
|---|---|
| `run_world.py` | 공정 흐름 통합 → 외부 요소 테이블 → 월드 모델 v10 학습 → 체크포인트 반분 선택 → 현실성 판정 |
| `run_factors.py` | 습도 로트 위험, 생산지시 교체 직후 급변, 물리식 회귀 |
| `run_simulator.py` | history matching → 가상 150일 모델 적용·정책 → Recall → 실측 전이 평가 → 설정 구간 → 센서 → 경보 규칙 |
| `src/world/` | 월드 모델(`model.py` 초기 모델, `v4.py`~`v10.py` 구성 요소가 차례로 쌓임), 공정 흐름 통합(`data.py`), 외부 요소(`factors.py`, `factors2.py`, `lot_risk.py`), 현실성 판정(`jumps2.py`) |
| `src/simulator/` | 불량 메커니즘(`mechanism.py`), 파라미터 사전 범위(`priors.py`), 제품 프로필(`profile.py`), 하루 실행(`day.py`), 검사 정책(`policies.py`), 탐지 모델 등록(`detectors.py`), history matching(`history_match.py`), 시험장(`testbed.py`, `testbed_recall.py`), 실측 평가(`real_eval.py`), 설정 구간(`regime.py`), 센서(`sim_dataset.py`, `sim_model.py`, `sensor_sensitivity.py`), 물리식(`physics.py`), 로트 분포 목표 재현(`lot_dispersion.py`) |

## 보고서 절과 실행 단계·결과 파일

| 보고서 | 실행 | 결과 파일 (`outputs/`) |
|---|---|---|
| 4.1③ 습도 1SD당 로트 불량 1.30배 | `run_factors.py` | `factors/humidity_lot_risk.csv` |
| 4.1③ 생산지시 교체 직후 50샷에 급변 42% | `run_factors.py` | `factors/order_change_shot.csv` |
| 4.1③ 물리식 회귀 (충전 시간–사출속도) | `run_factors.py` | `factors/physics_monthout.csv` |
| 4.1③ 물리식 모델의 가스 경고 | `run_simulator.py --step transfer` | `simulator/phys_e1_by_reason.csv` |
| 4.2.1 월드 모델 | `run_world.py` | `world/v10/ckpt/iter_2000.pt`, `world/v10/split_select.csv` |
| 4.2.2 history matching (400 → 156조합) | `run_simulator.py --step calibrate` | `simulator/v5/hm_all.csv`, `hm_accepted.csv`, `hm_summary.csv` |
| 4.2.2 로트 불량률 분포 목표 재현 (보정 결과, 검증 아님) | `run_simulator.py --step calibrate` | `simulator/lot_dispersion.csv` |
| 4.2.3 흔들림·구분 점수·급변 건수 | `run_world.py` | `world/jumps/compare_dev.csv` |
| 4.2.3 생성 공정값의 물리 관계 | `run_simulator.py --step realism` | `simulator/physics_world.csv` |
| 4.3.2 가상 150일 유형별 검출·ARL0 | `run_simulator.py --step testbed` | `simulator/wm_v5_models.csv`, `wm_v5_arl.csv` |
| 4.3.2 Recall@검사비율 | `run_simulator.py --step recall` | `simulator/simae_wm_recall.csv` |
| 4.3.3 가상 학습 모델의 실측 성능 | `run_simulator.py --step transfer` | `simulator/e1_falsealarm.csv`, `e1_by_reason.csv`, `e2_inject.csv` |
| 4.3.4 설정 구간 의존성 | `run_simulator.py --step regime` | `simulator/regime_check.csv` |
| 4.4 센서 추가 효과·측정 방식·정밀도 | `run_simulator.py --step sensors` | `simulator/sim_model/recall.csv`, `sensor_gain.csv`, `types.csv`, `sensor_sensitivity.csv` |
| 4.5.1 검사 정책 P0~P4 | `run_simulator.py --step testbed` | `simulator/wm_v5_gain.csv`, `wm_v5_policies.csv` |
| 4.5.2 설정 변경 직후 경보 | `run_simulator.py --step rules` | `simulator/wm_v5_conditions.csv` |

## 탐지 모델 (`src/simulator/detectors.py`)

| 이름 | 내용 | 쓰는 곳 |
|---|---|---|
| `final_ae` | 제출 경보 모델(`run_final.py` ALARM_CONFIG). 첫 라벨 전까지 학습 | 실측 평가 4.3.3 |
| `final_deploy` | 제출 경보 모델, 배포 설정(제공 기간 끝까지 학습) | 시험장 4.3.2·4.5 |
| `final_sim_clean` | 같은 구조를 가상 정상 샷 20일로 학습. 데이터 시드 SEED+500, 실측 라벨 기간 문맥 제외 (결과 보기 전 고정) | 4.3 |
| `iforest`, `speed_rule`, `physics_ad` | 비교 모델 (정책 효과의 모델 의존성, 물리식 잔차) | 4.1③·4.5.1 |

모든 모델은 같은 계약을 따릅니다: `fit(train)`은 라벨 없이 과거 정상 샷으로 학습하고 경보선을 그 안에서 정하며, `score(X, session)`은 같은 세션의 과거 샷에만 의존합니다.

## 시험장 설계 요약

- **하루:** 제품 프로필 세션 구조 + 생산지시 교체(샷당 0.005) + 그날 습도. 공정값은 월드 모델 v10이 실측 세션 앞 32샷을 문맥으로 생성합니다.
- **메커니즘 불확실성:** history matching 통과 156조합에서 10일마다 하나를 뽑고, 벤트 막힘은 날짜 사이에 이어 가며 정비 주기마다 초기화합니다.
- **공통 난수:** 같은 하루에 모델·정책만 바꿔 비교합니다. 비교 모델 수를 바꿔도 가상 하루는 같습니다.
- **정책 불확실성:** 하루 단위 부트스트랩과 조합 단위 부트스트랩(조합을 다시 뽑고 그 조합의 날을 모두 포함), 조합별 이득 > 0 비율을 함께 냅니다.
