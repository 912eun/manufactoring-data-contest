# 예측 결과

샷·부품 식별자와 생산 시각이 포함된 예측 CSV는 배포하지 않습니다. 데이터를 별도로 준비한 뒤 `python run_final.py`를 실행하면 `outputs/final/predictions_external_shots.csv`와 `predictions_external_parts.csv`가 생성됩니다.

| 열 | 의미 |
|---|---|
| `gate` | `score` 또는 입력 범위 밖 세팅의 `skip:setting_mismatch` |
| `ae_score` | 샷 단위 재구성 오차 |
| `risk_pct` | 기준 샷 분포 안의 점수 백분위 |
| `ratio_pct` | 같은 세션의 최근 기준 샷 대비 비율 백분위 |
| `risk_band`, `defect_rate`, `defect_rate_lo`, `defect_rate_hi` | 불량률 대응표 구간·추정치·95% 구간 |
| `inspect_now` | 실시간 검사 대상 여부 |
| `startup_window` | 세션 초반 20샷 표시 |
| `day_rank`, `inspect_10`, `inspect_20` | 같은 제품·날짜 안의 순위와 검사 대상 |
| `ae_ratio`, `alarm_ratio`, `shot_alarm`, `process_alarm`, `alarm_withheld` | 적응형 비율·샷/공정 경보·초반 판정보류 |

순위 모델과 경보 모델의 설정은 다릅니다. 운영 규칙 중 일부는 외삽 결과를 확인한 뒤 보완했으므로, 운영 표시 자체를 독립 검증된 불량 예측 확률로 해석하지 않습니다.
