# 제6회 K-인공지능 제조데이터 분석 경진대회: 사출 검사 우선순위

사출이 끝난 CN7·RG3 샷 중 **어떤 것을 먼저 검사할지** 순위를 매기는 과제입니다. 이 레포에는 **전처리 코드와 문서**만 있고, 데이터는 올리지 않습니다(`.gitignore`).

## 실행

```bash
pip install -r requirements.txt
python run_preprocess.py
```

- **데이터 위치:** 환경변수 `MFG_DATA_DIR` → 레포 안 `dataset/` → 레포 옆 `../dataset/` 순서로 찾습니다.
- **필요한 파일:** KAMP 원본 `labeled_data.csv`, `unlabeled_data.csv`, `moldset_labeled.csv`와 대회 파일 `moldset_{labeled,unlabeled}_{cn7,rg3}.csv`. 대회 규정상 원본 사용이 허용됨을 확인했습니다.
- **실행 시 하는 일:**
  - 대회 파일과 원본의 연결을 검증합니다.
  - 단계별로 행을 제외하고, 그 수를 출력합니다.
  - 운영 검문 규칙과 전처리 판정이 같은지 확인합니다.
  - 결과를 `outputs/data/`에 저장합니다.
- 규칙이 데이터와 어긋나면 `assert`로 중단됩니다.

## 구조

```
├── run_preprocess.py      한 명령 진입점
├── requirements.txt       실행 확인된 패키지 버전 (Python 3.13.5)
├── src/
│   ├── config.py          경로·상수 (대상 설비, RPM 변경 시점, 세팅 지문, 입력 24열, 제외 열)
│   ├── loading.py         원본 로딩(P1), 제공 라벨 판별, 대회 파일 ↔ 원본 재표준화 검증(P4)
│   ├── cleaning.py        대상 한정·라벨(P2~P3), RPM 보정(P5), 제외 플래그(P6~P9), 점검(P10), 파생(P12), 샷 묶기(P13)
│   └── gate.py            운영용 입력 검문 input_gate (점수화 전에 학습 범위 밖 기록 거르기)
├── docs/
│   ├── 01_preprocessing.md        전처리 단계 P1~P13, "세팅"이란, 저장 파일, 운영 검문
│   ├── 02_data_audit.md           측정 단위·기록 형식 감사 (RPM ×10, 배압, 0값 행, 세팅 불일치)
│   ├── 03_evaluation_report.md    새 분할(forward/block_out/group5)에서의 재평가 결과
│   ├── guide/                     팀 합의 평가 설계 가이드와 평가지표 정의
│   └── archive/                   이전 정리본 (2026-10-01, 일부 결론 변경됨)
└── outputs/               실행 시 생성 (data/, data/set_aside/)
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

## 아직 올리지 않은 것

- 분할 생성(`make_splits.py`)과 재평가(`run_eval.py`) 코드. 결과는 `docs/03_evaluation_report.md`에 있습니다.
- EDA·모델 비교 노트북 (`eda/*.ipynb`)
