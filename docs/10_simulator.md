# 가상 사출기와 현장 활용 — 재현 안내 (보고서 제4장)

보고서 제4장(현장 활용방안)과 제5장에서 인용한 결과를 만드는 코드와 결과 파일입니다.

```bash
bash run_simulator.sh          # 학습된 월드 모델·history matching 결과가 있으면 재사용
FULL=1 bash run_simulator.sh   # 처음부터 (노트북 기준 수 시간)
```

## 구성

| 폴더 | 내용 |
|---|---|
| `world/` | 정상 공정값 월드 모델 v10 (같은 공장 사출기 13대로 학습, GRU 혼합·RevIN·이산화 우도·유지/이동 상태), 외부 요인 테이블, 현실성 판정 |
| `twin/` | 불량 메커니즘 (벤트 막힘 → 가스 → 미성형, 재료 수분, 설비 급변, 기동·교체 초기 불량, 로트 성향), 파라미터 사전 범위, 검사 정책 실행 |
| `bench/` | 탐지 모델 등록(`detectors.py`), history matching, 시험장(`wm_lab.py`), 실측 평가(`run.py`), 센서 실험, 물리식 회귀 |
| `analysis/` | 로트 불량률 분포 비교 |

## 보고서 절과 코드·결과 대응

| 보고서 | 명령 | 결과 파일 (`outputs/`) |
|---|---|---|
| 4.1③ 습도 1SD당 로트 불량 1.30배 | `python -m world.lot_risk` | `world/pipeline_risk.csv` |
| 4.1③ 생산지시 교체 직후 50샷에 급변 42% | `python -m world.factors2` | `world/factors2_shot.csv` |
| 4.1③ 물리식 회귀 (충전 시간–사출속도) | `python -m bench.physics monthout` | `bench/physics_monthout.csv` |
| 4.1③ 물리식 모델의 가스 경고 | `python -m bench.run falsealarm --models=physics_ad --tag=phys` | `bench/phys_e1_by_reason.csv` |
| 4.2.1 월드 모델 | `python -m world.data` → `world.v10 train` → `world.v10 split` | `world/v10/ckpt/iter_2000.pt`, `world/v10/split_select.csv` |
| 4.2.2 history matching (400 → 156조합) | `HM_LOTDEF=order python -m bench.history_match --v5` | `twin/v5/hm_all.csv`, `hm_accepted.csv`, `hm_summary.csv` |
| 4.2.3 흔들림·구분 점수·급변 건수 | `python -m world.jumps2` | `world/jumps/compare_dev.csv` |
| 4.2.3 가상 로트 불량률·로트 간 퍼짐 | `python -m analysis.lot_dispersion` | `bench/lot_dispersion.csv` |
| 4.2.3 생성 공정값의 물리 관계 | `python -m bench.physics world` | `bench/physics_world.csv` |
| 4.3.2 가상 150일 유형별 검출·ARL0 | `python -m bench.wm_lab --days=150 --models=...` | `bench/wm_v5_models.csv`, `wm_v5_arl.csv` |
| 4.3.2 Recall@검사비율 | `python -m bench.wm_recall --days=150 --models=final_sim_clean,final_deploy --tag=simae` | `bench/simae_wm_recall.csv` |
| 4.3.3 가상 학습 모델의 실측 성능 | `python -m bench.run all --models=final_ae,final_sim_clean` | `bench/e1_falsealarm.csv`, `e1_by_reason.csv`, `e2_inject.csv` |
| 4.3.4 설정 구간 의존성 | `python -m bench.regime` | `bench/regime_check.csv` |
| 4.4 센서 추가 효과 | `python -m bench.sim_dataset` → `bench.sim_model` | `sim_model/recall.csv`, `sensor_gain.csv`, `types.csv` |
| 4.4 센서 측정 방식·정밀도 | `python -m bench.sensor_sensitivity` | `sim_model/sensor_sensitivity.csv` |
| 4.5.1 검사 정책 P0~P4 | `python -m bench.wm_lab --days=150 --models=...` | `bench/wm_v5_gain.csv`, `wm_v5_policies.csv` |
| 4.5.2 설정 변경 직후 경보 | `python -m bench.wm_lab --conditions --days=30` | `bench/wm_v5_conditions.csv` |

## 탐지 모델 (`bench/detectors.py`)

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
