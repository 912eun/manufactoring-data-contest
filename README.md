# 디지털 트윈 기반 사출성형 불량 경보 프레임워크

[![Python 3.13.5](https://img.shields.io/badge/Python-3.13.5-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![LightGBM](https://img.shields.io/badge/LightGBM-298E46?style=flat&logo=python&logoColor=white)](https://lightgbm.readthedocs.io/)

사출 공정의 이상 징후를 감지하고, 제한된 검사 인력으로 어떤 제품을 먼저 확인할지 결정하는 프로젝트입니다. 실측 데이터의 탐지 한계를 분석한 뒤, 가상 사출기에서 추가 센서와 검사 정책을 검증하는 흐름으로 구성했습니다.

## 01. 문제와 데이터

공정값이 비슷해도 제품의 품질은 달라질 수 있습니다. 금형 내부의 가스 배출, 원재료의 수분, 캐비티 상태처럼 불량에 영향을 주는 요인이 설비 로그에는 충분히 기록되지 않기 때문입니다. 불량 라벨도 적고 특정 생산 시기에 몰려 있어, 무작위 분할에서 얻은 높은 정확도를 다음 생산 시기의 성능으로 받아들이기 어렵습니다.

분석 대상은 우진 650톤 2호기에서 생산한 CN7·RG3 제품입니다. 좌·우 제품 기록을 한 번의 사출 단위인 *샷*으로 묶고, 시간·설비·세팅을 정리해 평가했습니다.

| 구분 | 규모 | 용도 |
|---|---:|---|
| 제공 라벨 구간 | 1,197샷 · 불량 39샷 | 모델 비교·평가 설정 |
| 비라벨 공정 구간 | 20,803샷 | 정상 공정의 분포 파악 |
| 별도 외삽 구간 | 1,427샷 · 불량 13샷 | 이후 생산 시기에서의 탐지 한계 확인 |
| 공정 입력 | 24개 변수 | 압력·온도·시간 등 설비 관측값 |

## 02. 분석 흐름

![실측 분석에서 가상 사출기와 검사 정책으로 이어지는 흐름](docs/images/manufacturing-flow.svg)

검사량을 상위 10%로 제한했을 때 실제 불량을 얼마나 포함하는지 `Recall@10%`로 측정했습니다. 생산 시기를 구분해 평가하며, 불량이 특정 블록에만 있는 CN7과 RG3의 평가 가능 조건을 나눴습니다.

| 분할 | 방식 | 용도 |
|---|---|---|
| forward | 과거 블록 학습 → 이후 블록 평가 | 주 평가, RG3 판정 |
| block_out | 한 블록을 제외하고 학습 | 시간 일반화 보조 평가. CN7은 불량이 첫 블록에만 있어 비지도 모델의 판정에 사용 |
| group5 | 샷 단위 5겹 분할 | 성능 상한 진단용. 단독 성능 근거로 사용하지 않음 |

지도학습 모델은 시기를 섞은 평가에서 높게 나와도 다음 생산 구간에서는 성능이 크게 떨어졌습니다. 이에 정상 공정을 학습하는 오토인코더(AE)를 사용하고, 재구성 오차를 이상 점수와 검사 순위로 연결했습니다.

| 모델 구성 | 역할 |
|---|---|
| 샷 단위 AE | 정상 공정에서 벗어난 정도를 점수화 |
| 제품별 순위 모델 | CN7은 온도를 제외한 15개 변수, RG3는 24개 변수 사용 |
| 운영용 경보·입력 검사 | 새로운 설비 세팅 등 학습 범위 밖 입력을 구분하고 경보 조건 적용 |

별도 외삽 구간의 상위 10% 검사에서 CN7은 불량 6샷 중 5샷, RG3는 7샷 중 0샷을 포함했습니다. 불량 수가 적어 일반화를 단정할 수 없으며, 경보 기준 등 일부 운영 규칙은 이 결과를 본 뒤 보완했습니다. 따라서 외삽 순위 결과와 후속 운영 규칙의 성능을 구분합니다. [모델 구현](src/autoencoder.py), [평가 코드](run_eval.py)

### 모델 설정

순위 모델과 공정 경보는 같은 AE 구현을 쓰되 입력과 기준 기간을 구분합니다. 모델의 원래 재구성 오차와 같은 세션의 최근 기준 샷 대비 비율도 별도로 계산합니다.

| 항목 | 설정 |
|---|---|
| 구조 | `d → 16 → 6 → 16 → d`, 은닉층 Tanh, 출력층 Linear |
| 순위 입력 | CN7 `d=15` (온도 제외), RG3 `d=24` |
| 학습 | Adam, 학습률 `1e-3`, weight decay `1e-4`, batch 64 |
| 종료 | 최대 500 epoch, patience 20 |
| 기준 샷 분할 | 시간순 70% 학습 / 10% 조기 종료 / 20% 경보선 산정 |
| 시드 | 0·1·2·3·4 모델의 재구성 오차 평균 |
| 경보 | holdout 99.5% 분위, 같은 세션 최근 10샷 중 3샷 초과 시 공정 경보 |

최종 순위 모델은 제공 기간 전체를 기준으로 학습합니다. CN7 경보 입력·기준 완화, 불량률 대응표의 단조 병합, 세션 초반 표시는 외삽 결과를 본 뒤 보완한 운영 규칙입니다. 외삽 순위 평가와 이 규칙들의 성능을 같은 독립 검증으로 해석하지 않습니다.

## 03. 가상 사출기

실측 데이터에 없는 원인을 무조건 예측하려 하기보다, 어떤 원인·센서·검사 규칙이 탐지에 도움이 되는지 실험할 환경을 만들었습니다.

![실측 공정과 가정한 불량 메커니즘을 구분한 가상 사출기 구조](docs/images/manufacturing-architecture.svg)

실선은 실측 자료에 기반한 흐름, 점선은 직접 관측할 수 없어 가정한 메커니즘입니다. 가상 사출기는 실제 설비를 그대로 복제했다고 주장하는 모델이 아니라, 관측 결과와 양립하는 조건에서 대안을 비교하는 시험 환경입니다.

### 경보와 검사 정책

![같은 검사량의 가상실험에서 무작위 검사와 제안 정책의 불량 포착률 비교](docs/images/inspection-policy.svg)

*가상실험 결과입니다. CN7은 19.8% → 32.7%, RG3는 24.1% → 42.6%로 불량 포착률이 높아졌습니다. 각 제품 내에서 검사량을 맞췄으며, 현장 운영에서 측정한 개선율은 아닙니다.*

| 검증 항목 | 결과 | 해석 범위 |
|---|---|---|
| 실측 변화 주입 실험 | 390개 지점 중 기존 AE 23개 경보 → 가상 데이터 학습 모델 193개 경보 | 실제 공정에 측정된 변화를 주입한 실험이며, 자연 발생 불량의 현장 탐지율과 다름 |
| 추가 센서 비교 | 압력·습도·가동 시작 기록을 포함해 관측 가능성 점검 | 관측되지 않은 원인을 센서로 보완하는 조건 실험 |
| 검사 정책 | 경보 우선 검사 + 무작위 검사 + 인접 샷 확인 | 탐지 가능한 이상과 관측 밖 불량을 함께 다루는 운영안 |

가상 환경의 검사 정책은 불량 발견 시 앞뒤 10샷 확인, 가동·세팅 변경 직후 30샷 점검, 습도 조건을 반영한 무작위 검사 등을 조합합니다. 이 30샷 정책은 최종 예측 파일의 `startup_window` (세션 초반 20샷)와 별도입니다. 세팅 변경 직후의 일시적 변화에는 경보 억제를 적용하고, 학습 범위 밖 세팅은 별도로 표시합니다.

## 04. 활용 구조와 한계

![입력 검문, 이상 경보, 불량 위험 순위와 검사 피드백 구조](docs/images/manufacturing-policy.svg)

공정 수집 → 입력 범위 확인 → 이상 경보 → 검사 우선순위 → 검사 결과 기록 → 가상 환경 보정으로 이어지는 운영 구조를 제안합니다. 현장 적용 전에는 실제 센서와 검사 이력으로 탐지율·오경보·검사 부담을 다시 평가해야 합니다.

- 실측 불량 라벨이 적고 특정 시기에 집중되어 있습니다. 특히 RG3는 기존 공정값만으로 선별할 근거가 부족했습니다.
- 가상 실험의 개선율은 숨은 원인에 대한 가정에 의존합니다. 실제 불량 감소나 비용 절감 실적으로 해석하지 않습니다.
- 외부 기상 자료는 공장 위치를 울산으로 가정해 연결했습니다. 현장 습도 센서의 대체 관측값이라는 한계가 있습니다.

## 05. 재현

기존 실행 기록의 환경은 Python 3.13.5이며, 패키지 버전은 [requirements.txt](requirements.txt)에 고정돼 있습니다. 모든 명령은 저장소 루트에서 실행합니다.

```bash
git clone --branch main https://github.com/912eun/manufactoring-data-contest.git
cd manufactoring-data-contest
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 원 제공처에서 받은 파일을 저장소 밖에 준비
export MFG_DATA_DIR="/path/to/manufacturing-data"
```

입력 파일과 폴더 구성은 [데이터 준비](dataset/README.md)를 참고하세요. `.csv.gz`는 압축을 풀지 않고 읽을 수 있습니다.

### 전처리·평가·최종 모델

```bash
python run_preprocess.py
python run_splits.py
python run_eval.py
python run_final.py
```

| 단계 | 생성 결과 |
|---|---|
| 전처리 | `outputs/data/`: 샷 통합·시기 구분·제외 기록 |
| 평가 분할 | `outputs/splits/`: 분할 목록·샷 메타 정보·누수 점검 |
| 기준 모델 | `outputs/eval/`: LightGBM·CatBoost·RF 평가 |
| 최종 AE | `outputs/final/`: 모델·경보 기준·샷/부품 단위 예측 |

추가 분석은 위 결과를 만든 뒤 실행합니다.

```bash
python run_1_figures.py      # EDA 그림·변수 순위
python run_autoencoder.py   # AE 설정 선택 과정
python run_shap.py          # 저장된 최종 순위 모델 해석
python run_eval.py --drop-rpm
```

`run_final.py --target provided`는 학습에 사용한 제공 기간의 점수를 확인하는 용도이며, 독립적인 성능 평가가 아닙니다.

### 가상 사출기

```bash
# 전처리·분할 다음 실행
python run_world.py
python run_factors.py
python run_simulator.py

# 특정 단계만 실행
python run_simulator.py --step calibrate --step testbed
```

`run_world.py`는 다른 설비의 생산 흐름과 외부 데이터로 정상 공정 모델을 학습합니다. `run_factors.py`는 월드 모델의 `shots.parquet`·`factors.parquet`를 읽고, `run_simulator.py`는 `outputs/world/v10/ckpt/`의 체크포인트를 사용합니다. 가상 사출기만 재현할 때는 `run_eval.py`·`run_final.py`를 먼저 실행할 필요가 없습니다.

| 단계 옵션 | 내용 |
|---|---|
| `calibrate` | 제품 프로필·history matching·로트 분포 보정 |
| `realism` | 보정에 사용하지 않은 물리 관계 확인 |
| `testbed`, `recall` | 가상 150일의 탐지 모델·검사 정책 비교 |
| `transfer` | 실측 불량·오경보·변화 주입 평가 |
| `regime` | 설비 세팅 구간에 따른 의존성 |
| `sensors` | 가상 라벨 학습·추가 센서·측정 정밀도 비교 |
| `rules` | 세팅 변경 직후 경보 규칙 |

학습에 수 시간이 걸릴 수 있습니다. 기존 결과가 있으면 일부 단계를 건너뜁니다. 다시 계산하려면 `run_world.py --retrain` 또는 `run_simulator.py --recalibrate`를 사용합니다. 옵션을 지원하지 않는 스크립트는 `--help`를 주어도 실행되므로 위 실행 명령과 각 파일의 진입점을 확인하세요.

## 06. 코드와 산출물

| 경로 | 내용 |
|---|---|
| `src/config.py`, `loading.py`, `cleaning.py` | 데이터 위치·입력 열·원본 연결·샷 통합 |
| `src/splits.py`, `metrics.py` | 생산 시기별 평가·누수 검사·검사량별 재현율 |
| `src/autoencoder.py`, `gate.py`, `models.py` | AE·입력 범위 확인·기준 모델 |
| `src/world/` | 정상 공정 모델·외부 요인·현실성 판정 |
| `src/simulator/` | 불량 메커니즘·현실성 보정·검사 정책·센서 실험 |
| `run_*.py` | 분석 단계별 실행 진입점 |
| `docs/images/` | 분석 흐름·아키텍처·검증 결과 그림 |
| `dataset/README.md` | 별도 데이터 준비 방법 |
| `submission/README.md` | 로컬에서 생성하는 예측 파일의 열 설명 |

`outputs/`는 실행할 때 생성됩니다.

데이터 출처는 대회 제공 사출성형 데이터, KAMP 사출성형기 AI 데이터셋 및 사출성형 예지보전 AI 데이터셋, [Open-Meteo Historical Weather](https://open-meteo.com/en/docs/historical-weather-api)입니다. 외부 기상·예지보전 자료는 가상 사출기 분석에 사용하며 실측 품질 모델의 평가와 구분합니다.
