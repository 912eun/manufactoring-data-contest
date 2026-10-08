# 제6회 K-인공지능 제조데이터 분석 경진대회: 사출 검사 우선순위

사출이 끝난 CN7·RG3 샷 중 **어떤 것을 먼저 검사할지** 순위를 매기는 과제입니다. 이 레포에는 **데이터(`dataset/`)와 전처리·평가 분할·평가·병합데이터셋·가상 사출기(보고서 4장) 코드, 문서**가 같이 있어서 clone 후 바로 재현됩니다. 생성 결과(`outputs/`)만 올리지 않습니다.

## 환경 준비

Python 3.13.5에서 실행을 확인했습니다. 레포 폴더에서 가상환경을 만들고 패키지를 설치합니다.

```bash
python -m venv .venv
source .venv/Scripts/activate   # Windows Git Bash (PowerShell: .venv\Scripts\Activate.ps1, cmd: .venv\Scripts\activate.bat, macOS·Linux: source .venv/bin/activate)
pip install torch --index-url https://download.pytorch.org/whl/cpu   # (선택) GPU 없으면 CPU 버전 torch 먼저
pip install -r requirements.txt
```

- `torch`는 오토인코더(`run_autoencoder.py`, `run_final.py`, `run_shap.py`)와 가상 사출기(`run_world.py`, `run_factors.py`, `run_simulator.py`)에, `shap`은 `run_shap.py`에, `scipy`·`statsmodels`는 가상 사출기(`run_world.py`, `run_factors.py`, `run_simulator.py`)에만 필요합니다. 전처리·분할·`run_eval.py`만 돌릴 때는 없어도 됩니다.
- PowerShell에서 `Activate.ps1`이 실행 정책 때문에 막히면 `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`를 한 번 실행합니다.

## 실행

모든 명령은 레포 폴더(`README.md`가 있는 곳)에서 실행합니다. 위에서부터 순서대로 돌리면 됩니다. 앞 단계의 `outputs/`를 다음 단계가 읽습니다. 각 스크립트의 옵션은 `--help`로 볼 수 있습니다.

```bash
python run_preprocess.py   # 전처리 → outputs/data/
python run_splits.py       # 평가 분할 3종 → outputs/splits/
python run_1_figures.py    # (보고서 1장) EDA 그림 8장 + 변수 순위 표(fig_1.5.4_variable_ranking.csv) → outputs/figures/
python run_eval.py         # LightGBM·CatBoost·RF 보간 평가 + 외삽 확인 + 판정 분할 표 → outputs/eval/ (약 1분)
python run_eval.py --drop-rpm   # (보조) Average_Screw_RPM 제외 23개 입력으로 같은 평가 → outputs/eval_no_rpm/
python run_eval.py --models 이름,이름   # (실험) src/models.VARIANTS에 등록한 모델만 골라 평가 → outputs/eval_variants/
python run_autoencoder.py  # 샷 단위 오토인코더(PyTorch): 보간으로 설정 선택 + 외삽 확인 → outputs/autoencoder/ (8코어 약 15분)
python run_final.py        # 최종 모델: 입력 검문 + 불량률 대응표 + AE 학습·저장 + 외삽 기간 예측 파일 → outputs/final/ (약 10분)
python run_final.py --target provided   # (점수 확인) 제공 라벨 기간 샷을 예측. 학습에 쓴 기간이라 성능 근거는 아님
python run_shap.py         # (해석) 최종 순위 모델 SHAP → outputs/shap/
python build_merged.py     # (선택) 병합데이터셋: 대회 파일 + 원본 메타 열, 외삽셋 → outputs/merged/
python run_world.py        # (보고서 4장) 정상 공정값 월드 모델: 같은 공장 사출기 13대로 학습 + 현실성 판정 → outputs/world/ (학습 수 시간, 체크포인트가 있으면 건너뜀)
python run_world.py --retrain   # 결과·체크포인트가 있어도 공정 흐름 통합부터 다시 만들고 학습
python run_factors.py      # (보고서 4장) 공정값 밖 요인: 습도 로트 위험, 생산지시 교체 직후 급변, 물리식 회귀 → outputs/factors/
python run_simulator.py    # (보고서 4장) 가상 사출기: history matching → 모델 적용·검사 정책 → 실측 전이 → 센서 → 경보 규칙 → outputs/simulator/
python run_simulator.py --step calibrate --step testbed   # 고른 단계만 실행 (calibrate|realism|testbed|recall|transfer|regime|sensors|rules, 절별 결과는 docs/10)
python run_simulator.py --recalibrate   # 제품 프로필·history matching 결과가 있어도 다시 계산 (프로세스 8개 고정, 8코어 약 1시간)
```

- **단계 간 의존:** 보고서 4장만 재현할 때는 `run_preprocess.py` → `run_splits.py` → `run_world.py` → `run_factors.py` → `run_simulator.py`만 있으면 됩니다(`run_eval.py`·`run_autoencoder.py`·`run_final.py` 불필요. 시뮬레이터 안의 AE는 `outputs/simulator/`에 따로 학습·저장). `run_factors.py`는 `run_world.py` 1·2단계 결과(`outputs/world/shots.parquet`, `factors.parquet`)만 읽고, `run_simulator.py`는 월드 모델 체크포인트(`outputs/world/v10/ckpt/`)가 있어야 합니다.
- **calibrate 단계:** 결과가 있으면 제품 프로필·history matching은 건너뛰고, 로트 불량률 분포(`lot_dispersion`)만 매번 다시 계산합니다.

- **데이터 위치:** 레포 안 `dataset/`을 기본으로 씁니다(환경변수 `MFG_DATA_DIR` → 레포 안 `dataset/` → 레포 옆 `../dataset/` 순서). GitHub 100MB 제한 때문에 `unlabeled_data.csv`는 `.csv.gz`로만 올라가 있고, 코드가 압축본을 그대로 읽습니다(`src/config.data_file`).
- **필요한 파일:** KAMP 원본 `labeled_data.csv`, `unlabeled_data.csv`, `moldset_labeled.csv`와 대회 파일 `moldset_{labeled,unlabeled}_{cn7,rg3}.csv`. 대회 규정상 원본 사용이 허용됨을 확인했습니다.
- **보고서 4장만 쓰는 외부 데이터** (레포 `dataset/external/`에 포함):
  - `weather/ulsan_2020_hourly.csv`: 울산 2020년 시간별 기상(습도). 외부 요소 테이블과 습도 로트 위험에 사용(`src/world/factors.py`)
  - `kamp56/data/InjectionMolding_Raw_Data.csv.gz`: KAMP의 다른 사출성형 데이터셋. 월드 모델 v9·v10에서 처음 보는 설비의 가동 시작 구간에 사용(`src/world/v9.py`). 설명은 같은 폴더 `guidebook.txt`
- **실행 시 하는 일:**
  - 대회 파일과 원본의 연결을 검증합니다.
  - 단계별로 행을 제외하고, 그 수를 출력합니다.
  - 운영 검문 규칙과 전처리 판정이 같은지 확인합니다.
  - 결과를 `outputs/data/`에 parquet와 csv(엑셀 한글 호환)로 저장합니다.
- 규칙이 데이터와 어긋나면 `assert`로 중단됩니다.

## 구조

```
├── run_preprocess.py      전처리 진입점
├── run_splits.py          평가 분할 진입점 (forward / block_out / group5, 누수 자기 검사)
├── run_1_figures.py       보고서 1장 EDA 그림 (outputs/data/, outputs/splits/ + 1.6.3 그림용 원본 unlabeled_data.csv.gz)
├── run_eval.py            평가 진입점 (분할 파일만 읽어 fold마다 학습·예측 → 지표 요약, 외삽 확인)
├── run_autoencoder.py     오토인코더 평가 진입점 (과거 생산 샷으로 학습, 보간 점수로 설정 선택, 외삽 확인)
├── run_final.py           최종 모델 진입점 (제품별 AE를 제공 데이터 전체로 학습·저장, 예측 파일 생성)
├── run_shap.py            최종 순위 모델 해석 (SHAP, 변수별 재구성 오차 분해)
├── build_merged.py        병합데이터셋 생성 (단독 실행, src/ 미사용. 열 설명은 docs/06)
├── run_world.py           보고서 4장 월드 모델 진입점 (공정 흐름 통합 → 학습 → 체크포인트 반분 선택 → 현실성 판정)
├── run_factors.py         보고서 4장 공정값 밖 요인 진입점 (습도·생산지시 교체·물리식)
├── run_simulator.py       보고서 4장 가상 사출기 진입점 (단계별 실행 --step, 절별 결과는 docs/10)
├── CLAUDE.md              Claude Code 작업 규칙 (평가 가이드 준수, 설계안 먼저 승인)
├── requirements.txt       실행 확인된 패키지 버전 (Python 3.13.5)
├── dataset/               대회 파일, KAMP 원본(unlabeled_data는 .csv.gz), external/(4장용 기상·KAMP 다른 사출 데이터)
├── src/
│   ├── config.py          경로·상수 (대상 설비, RPM 변경 시점, 세팅 지문, 입력 24열, 제외 열)
│   ├── loading.py         원본 로딩(P1), 제공 라벨 판별, 대회 파일 ↔ 원본 재표준화 검증(P4)
│   ├── cleaning.py        대상 한정·라벨/외삽 분리(P2~P3), RPM 보정(P5), 제외 플래그(P6~P9), 점검(P10), 파생(P12), 샷 묶기(P13)
│   ├── gate.py            운영용 입력 검문 input_gate (점수화 전에 학습 범위 밖 기록 거르기)
│   ├── splits.py          샷 표(블록·사건·가동 초기), 분할 3종, assert_no_leak, fold 요약
│   ├── models.py          LightGBM·CatBoost(2.2 베이스라인), RF(2.1.1 가이드북 재현). 고정 하이퍼파라미터. 실험 모델은 VARIANTS에 추가
│   ├── autoencoder.py     샷 단위 오토인코더(PyTorch), 생산 흐름 production_stream, 과거 기준 샷, 적응형 비율, 공정 경보
│   ├── metrics.py         평가 지표: Recall@k(동점 기대값), Wilson CI, 사건 Recall, Lift, AP/AUROC, 원형 순열 p(모든 이동 정확 계산), 판정 분할 표
│   ├── world/             (4장) 정상 공정값 월드 모델: 공정 흐름 통합, 초기 모델과 v4~v10 구성 요소, 외부 요소(습도·생산지시 교체), 현실성 판정
│   └── simulator/         (4장) 가상 사출기: 불량 메커니즘·사전 범위·제품 프로필, 탐지 모델 등록, history matching, 시험장, 실측 평가, 센서, 물리식
├── docs/
│   ├── 01_preprocessing.md        전처리 단계 P1~P13, "세팅"이란, 저장 파일, 운영 검문
│   ├── 02_data_audit.md           측정 단위·기록 형식 감사 (RPM ×10, 배압, 0값 행, 세팅 불일치)
│   ├── 03_evaluation_design.md    평가 설계: 보간(제공 기간)·외삽(10/27~11/06)·비라벨 구간, 분할, CN7 제약
│   ├── 04_relative_features.md    _rz 수정 사항, 실험 결과(미채택 이유, 이전 구성 수치). 코드는 제거됨(커밋 65ff4a3에 있음)
│   ├── 05_methods_not_adopted.md  검토했으나 채택하지 않은 방법 4가지와 공통 결론 (이전 구성 수치)
│   ├── 06_merged_dataset.md       병합데이터셋 파일·열 정의와 사용 시 주의점
│   ├── 08_autoencoder.md          오토인코더 설계·선택 규칙·결과·한계, 확장 방법, 최종 모델(run_final)
│   ├── 09_rg3_detection_limits.md RG3 불량을 공정 데이터로 선별할 수 없는 근거와 운영 제안
│   ├── 10_simulator.md            보고서 4장 가상 사출기·현장 활용: 구성, 절별 실행 단계와 결과 파일
│   ├── guide/                     팀 합의 평가 설계 가이드와 평가지표 정의
│   └── archive/                   이전 정리본과 이전 구성(라벨 5,230행)의 평가 결과
└── outputs/               실행 시 생성 (data/, data/set_aside/, splits/, figures/, eval/, eval_no_rpm/, eval_variants/,
                           autoencoder/, final/, shap/, merged/, world/, factors/, simulator/)
```

## 데이터 구성

| 구간 | 내용 | 용도 |
|---|---|---|
| 보간 | 대회 제공 라벨 파일에 원본을 붙인 것(제공 기간). 2,393행 / 1,197샷, 불량 샷 39 | 학습·분할 3종·모델 선택 |
| 외삽 | 원본에만 있는 10/27~11/06. 2,837행 / 1,427샷, 불량 샷 13 | 최종 확인만. 이 점수로 아무것도 고르지 않음 |
| 비라벨 | 대회 비라벨 파일(정제 후 20,803샷) | 오탐률·드리프트 점검, 비지도 학습 |

> 외삽셋은 **대회 제공 데이터가 아니라, 우리가 KAMP 원본에서 따로 가져온 자체 테스트셋**입니다. 그래서 외삽셋 사정(정밀도, 불량 구성 등) 때문에 대회 제공 데이터의 전처리·입력 열을 바꾸지 않습니다. 외삽셋에 맞춰야 할 점이 있으면 기본 설정은 그대로 두고 보조 결과(예: `--drop-rpm`)로 따로 보고합니다.

## 전처리 핵심 (자세한 내용: `docs/01_preprocessing.md`)

| 문제 | 처리 |
|---|---|
| 평균 RPM이 2020-10-28 전후로 ×10 다르게 기록됨 | 이전 값 ÷10 (근거 확정: 보정 후 평균 < 최대). 보간 데이터는 모두 10/28 이전이라 학습 결과에는 영향이 없고, 외삽셋(10/29 이후 기록)과 단위를 맞추는 역할. 이 열은 기본 입력에 남기되, 뺀 결과도 `--drop-rpm`으로 따로 보고 |
| 배압 평균 > 최대 | 단위 문제 아님. 값은 그대로 입력에 쓰고, 파생 변수는 금지 |
| 배럴 T1·금형 T3·T4 동시 0인 행 | 결측이 아니라 **다른 기록 흐름** → 제외하고 `set_aside/`에 보관 |
| 품목명과 다른 금형 세팅(X1~X4 등) | 제외하고 `set_aside/`에 보관 |
| 미라벨 안의 라벨 중복 샷 | 미라벨 사용 시 제외 |
| 같은 샷의 LH/RH 2행 | 공정값이 같으므로 **샷 단위**로 묶음 |
| 원본에만 있는 10/27~11/06 라벨 | 학습·분할에 넣지 않고 **외삽셋**으로 분리 (`external_*`) |

## 평가 분할 (`run_splits.py`)

| 분할 | 방식 | 용도 |
|---|---|---|
| forward | 이전 블록으로 학습 → 다음 블록 평가 (embargo CN7 5샷, RG3 20샷) | **주 평가** |
| block_out | 블록 하나를 빼고 나머지(미래 포함)로 학습 | 보조: 처음 보는 시기로 일반화되는가 |
| group5 | 샷 단위 5겹 | 상한 진단. 단독으로 보고하지 않음 |

분할은 보간 구간 안에서만 만듭니다. 블록 = 30분 넘게 멈춘 뒤 다시 가동한 구간. 결과: 보간 샷 1,197개(불량 39, 사건 24), 외삽 샷 1,427개(불량 13, 사건 4)는 `external_shots.csv`로 따로 저장. fold별 평가 가능 여부는 `outputs/splits/fold_summary.csv`에 있습니다. **CN7은 보간 블록이 2개(불량은 10/16에만)라 지도학습 재현율을 보간에서 잴 수 없습니다** — `docs/03_evaluation_design.md` 3절.

## 새 모델을 비교하려면

1. `src/models.py`에 `fit(X_train, y_train, feats) → score(X)` 형식의 함수를 만들고 `VARIANTS`에 추가합니다.
2. `python run_eval.py --models 이름`을 실행합니다. 같은 분할, 같은 지표로 `outputs/eval_variants/이름/summary.csv`에 결과가 나옵니다. 순열 p는 정확 계산이라 함께 돌리는 모델 구성과 무관합니다.
3. 하이퍼파라미터는 결과를 보기 전에 정합니다. 결과를 보고 고르면 평가가 낙관적이 됩니다(가이드 §3).
4. forward를 중심으로 보고, block_out과 순열 p를 함께 봅니다. 보고는 [평가 설정]/[결과]/[한계] 형식으로 합니다.

## 지표 사용 예 (`src/metrics.py`)

```python
from src import metrics as M
# preds: 한 행 = (fold, 샷). 열: product, split, model, fold, order_idx, y, score, event_id
summary = M.summarize(fold_df, preds)   # Recall@10/20/50%, 95% CI, 사건 Recall, Lift, AP, AUROC, 순열 p
```

## 아직 올리지 않은 것

- 베이지안 모델 비교, 로트 단위 ERR 평가(로트 기록 누락으로 분모를 믿기 어려움)
- 초기 탐색 실험 스크립트(가동 초기 규칙, `_rz`, 견고성, 50샷 묶음, 순열 검정). 결과(이전 구성)는 `docs/04~05`, `docs/archive/`에 있습니다.
