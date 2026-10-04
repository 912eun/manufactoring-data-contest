# 제6회 K-인공지능 제조데이터 분석 경진대회: 사출 검사 우선순위

사출이 끝난 CN7·RG3 샷 중 **어떤 것을 먼저 검사할지** 순위를 매기는 과제입니다. 이 레포에는 **전처리·평가 분할 코드와 문서**만 있고, 데이터는 올리지 않습니다(`.gitignore`).

## 실행

```bash
pip install -r requirements.txt
python run_preprocess.py   # 전처리 → outputs/data/
python run_splits.py            # 평가 분할 (제공 라벨) → outputs/splits/
python run_eval.py              # 지도학습 7종 보조 평가 → outputs/eval/ (약 1분)
python run_eval_unlabeled.py    # 비지도 주 평가 (미라벨 학습, forward_all) → outputs/eval/unlabeled/
# 추가 라벨 포함 보조 결과: 위 세 명령에 --scope all → outputs/splits_all/, outputs/eval_all/
```

- **데이터 위치:** 환경변수 `MFG_DATA_DIR` → 레포 안 `dataset/` → 레포 옆 `../dataset/` 순서로 찾습니다.
- **필요한 파일:** KAMP 원본 `labeled_data.csv`, `unlabeled_data.csv`, `moldset_labeled.csv`와 대회 파일 `moldset_{labeled,unlabeled}_{cn7,rg3}.csv`. 대회 규정상 원본 사용이 허용됨을 확인했습니다.
- **실행 시 하는 일:**
  - 대회 파일과 원본의 연결을 검증합니다.
  - 단계별로 행을 제외하고, 그 수를 출력합니다.
  - 운영 검문 규칙과 전처리 판정이 같은지 확인합니다.
  - 결과를 `outputs/data/`에 parquet와 csv(엑셀 한글 호환)로 저장합니다.
- 규칙이 데이터와 어긋나면 `assert`로 중단됩니다.

## 구조

```
├── run_preprocess.py      전처리 진입점
├── run_splits.py          평가 분할 진입점 (forward / forward_all / block_out / group5, 누수 자기 검사)
├── run_eval.py            평가 진입점 (분할 파일만 읽어 fold마다 학습·예측 → 지표 요약)
├── run_eval_unlabeled.py  설계 B 주 평가 (비지도 모델을 미라벨로 학습, forward_all)
├── CLAUDE.md              Claude Code 작업 규칙 (평가 가이드 준수, 설계안 먼저 승인)
├── requirements.txt       실행 확인된 패키지 버전 (Python 3.13.5)
├── src/
│   ├── config.py          경로·상수 (대상 설비, RPM 변경 시점, 세팅 지문, 입력 24열, 제외 열)
│   ├── loading.py         원본 로딩(P1), 제공 라벨 판별, 대회 파일 ↔ 원본 재표준화 검증(P4)
│   ├── cleaning.py        대상 한정·라벨(P2~P3), RPM 보정(P5), 제외 플래그(P6~P9), 점검(P10), 파생(P12), 샷 묶기(P13)
│   ├── gate.py            운영용 입력 검문 input_gate (점수화 전에 학습 범위 밖 기록 거르기)
│   ├── splits.py          샷 표(블록·사건·가동 초기), 분할 3종, assert_no_leak, fold 요약
│   ├── models.py          기준선·모델 7종 (고정 하이퍼파라미터, 학습 fold 안 표준화). 새 모델은 MODELS에 추가
│   ├── features.py        상대 특징 rolling_rz (팀원 _rz 수정본, 기본 입력에는 미포함)
│   └── metrics.py         평가 지표: Recall@k(동점 기대값), Wilson CI, 사건 Recall, Lift, AP/AUROC, 원형 순열 p, 불량률 보정 Precision
├── docs/
│   ├── 01_preprocessing.md        전처리 단계 P1~P13, "세팅"이란, 저장 파일, 운영 검문
│   ├── 02_data_audit.md           측정 단위·기록 형식 감사 (RPM ×10, 배압, 0값 행, 세팅 불일치)
│   ├── 03_evaluation_report.md    추가 라벨 포함 재평가 결과 (보조, 06 참고)
│   ├── 04_relative_features.md    _rz 수정 사항, 실험 결과(미채택 이유), 사용법
│   ├── 05_methods_not_adopted.md  검토했으나 채택하지 않은 방법 4가지와 공통 결론
│   ├── 06_provided_data_results.md  **주 결과**: 제공 데이터 기준 평가 (설계 B, 초기허용불량 발견)
│   ├── 07_practical_pipeline.md     한계 정리, 불량 유형(A 급변 / B 에피소드), 실무 파이프라인 제안
│   ├── guide/                     팀 합의 평가 설계 가이드와 평가지표 정의
│   └── archive/                   이전 정리본 (2026-10-01, 일부 결론 변경됨)
└── outputs/               실행 시 생성 (data/, data/set_aside/, splits/)
```

## 전처리 핵심 (자세한 내용: `docs/01_preprocessing.md`)

| 문제 | 처리 |
|---|---|
| 평균 RPM이 2020-10-28 전후로 ×10 다르게 기록됨 | 이전 값 ÷10 (근거 확정) |
| 배압 평균 > 최대 | 단위 문제 아님. 값은 그대로 입력에 쓰고, 파생 변수는 금지 |
| 배럴 T1·금형 T3·T4 동시 0인 행 | 결측이 아니라 **다른 기록 흐름** → 제외하고 `set_aside/`에 보관 |
| 품목명과 다른 금형 세팅(X1~X4 등) | 제외하고 `set_aside/`에 보관 |
| 미라벨 안의 라벨 중복 샷 | 미라벨 사용 시 제외 |
| 같은 샷의 LH/RH 2행 | 공정값이 같으므로 **샷 단위**로 묶음 |

## 평가 분할 (`run_splits.py`)

| 분할 | 방식 | 용도 |
|---|---|---|
| forward | 이전 블록으로 학습 → 다음 블록 평가 (embargo CN7 5샷, RG3 20샷) | **주 평가** |
| block_out | 블록 하나를 빼고 나머지(미래 포함)로 학습 | 보조: 처음 보는 시기로 일반화되는가 |
| group5 | 샷 단위 5겹 | 상한 진단. 단독으로 보고하지 않음 |

블록 = 30분 넘게 멈춘 뒤 다시 가동한 구간. 결과: 샷 2,624개(불량 52, 사건 28). fold별 평가 가능 여부는 `outputs/splits/fold_summary.csv`에 있습니다.

## 새 모델을 비교하려면

1. `src/models.py`에 `fit(X_train, y_train, feats) → score(X)` 형식의 함수를 만들고 `MODELS`에 추가합니다.
2. `python run_eval.py`를 실행합니다. 같은 분할, 같은 지표, 같은 기준선으로 `outputs/eval/summary.csv`에 결과가 나옵니다.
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
- 오늘 실험 스크립트(가동 초기 규칙, `_rz`, 견고성, 50샷 묶음, 순열 검정). 결과는 `docs/03~05`에 있습니다.
- EDA·모델 비교 노트북 (`eda/*.ipynb`)
