# 데이터 준비

대회·KAMP 원본은 재배포하지 않습니다. 각 제공처에서 이용 권한을 확인하고 받은 파일을 저장소 밖의 한 폴더에 준비하세요. 행 단위 원본·가공 데이터와 예측 결과를 Git에 추가하지 않습니다.

```text
manufacturing-data/
├── labeled_data.csv
├── unlabeled_data.csv.gz
├── moldset_labeled.csv
├── moldset_labeled_cn7.csv
├── moldset_labeled_rg3.csv
├── moldset_unlabeled_cn7.csv
├── moldset_unlabeled_rg3.csv
└── external/
    ├── weather/ulsan_2020_hourly.csv
    └── kamp56/data/InjectionMolding_Raw_Data.csv.gz
```

```bash
export MFG_DATA_DIR="/path/to/manufacturing-data"
```

`src/config.py`는 이 경로를 우선 사용하며 `.csv` 대신 `.csv.gz`도 읽습니다. 환경변수를 지정하지 않으면 저장소 안 `dataset/`, 인접 `../dataset/`를 차례로 확인합니다.

| 자료 | 용도 | 제공처 |
|---|---|---|
| `moldset_*_{cn7,rg3}.csv` | 대회 제공 라벨·비라벨 구간 | 제6회 K-인공지능 제조데이터 분석 경진대회 제공 자료 |
| `labeled_data`, `unlabeled_data`, `moldset_labeled` | 원본 연결·시간 복원·별도 외삽 평가 | KAMP 사출성형기 AI 데이터셋, [KAMP](https://www.kamp-ai.kr/) |
| `InjectionMolding_Raw_Data` | 다른 설비의 가동 시작 구간 확인 | KAMP 사출성형 예지보전 AI 데이터셋 |
| `ulsan_2020_hourly.csv` | 가상 사출기의 기상·외부 요인 | [Open-Meteo Historical Weather](https://open-meteo.com/en/docs/historical-weather-api) |

기상 파일은 2020년, 위도 35.536·경도 129.281, `Asia/Seoul` 시간대를 사용한 시간별 자료입니다. 필요한 열은 `time`, `temperature_2m`, `relative_humidity_2m`, `dew_point_2m`, `precipitation`입니다. 울산은 실제 공장 위치가 확인된 값이 아니라 실험의 위치 가정입니다.

전처리·순위 모델에는 대회 데이터와 연결 원본이 필요합니다. `external/`의 두 자료는 정상 공정 모델·가상 사출기 실험에서 추가로 사용합니다. 이용 권한이 없는 자료를 구하거나 추정 데이터로 바꿔도 같은 결과가 재현된다고 주장하지 않습니다.
