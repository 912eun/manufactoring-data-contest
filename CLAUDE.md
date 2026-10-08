# 프로젝트 작업 규칙

모델링/평가 작업을 시작하기 전에 다음을 확인하고 따른다.

1. `docs/guide/eval_period_design_guide.md` — 평가 set 설계 핵심 규칙. 반드시 지킨다.
2. `docs/guide/EVALUATION_METRICS.md` — 주 평가지표(Recall@검사비율 등) 정의.
3. `docs/guide/eval_period_design_appendix.md` — 세부 구현(분할 코드, embargo 산정, 진단법)은
   지금 전부 읽지 말고, 실제로 그 단계를 구현할 때만 해당 절을 찾아서 참조한다.
4. `docs/guide/eval_period_reference_numbers.md` — 이 프로젝트 고유 수치. 재현/비교 참고용일 뿐,
   다른 데이터나 다른 제품에 그대로 적용하지 않는다.

## 작업 방식

- 분할 코드를 쓰기 전에 설계안(예측 시점, 평가 단위, 분할 3종, 구간 라벨링, 학습 기간 후보)을
  표로 먼저 보여주고 사용자 승인을 받은 뒤에 코드를 작성한다.
- 가이드의 규칙을 못 지키는 상황이면 임의로 생략하지 말고, 이유와 대안을 먼저 보고한다.
- 결과를 보고할 땐 가이드 §4(보고 형식)에 맞춰 [평가 설정]/[결과]/[한계]를 항상 포함한다.
- 안티패턴 표(가이드 §3)에 걸리는 게 보이면 즉시 멈추고 알린다.
- 새 모델·앙상블의 점수 함수는 샷마다 독립이어야 한다(같은 샷 = 같은 점수). 정규화·순위·가중 기준은 학습 fold에서만 정한다. 자세한 이유는 `src/models.py` 맨 위 설명.
- 새 실험 모델은 `src/models.py`에 fit 함수로 추가하고 `VARIANTS`에 등록한 뒤 `python run_eval.py --models 이름`으로 실행한다(결과는 `outputs/eval_variants/`, 판정 분할 표도 출력). 기본 `MODELS`(LightGBM·CatBoost·RF, 결과 `outputs/eval/`는 보고서 표의 출처)에는 넣지 않는다. 순열 p는 난수 없이 정확 계산하므로 모델 구성이 바뀌어도 다른 모델의 p값은 그대로다.

## 데이터·코드 위치 (레포)

- 전처리 규칙은 `docs/01_preprocessing.md`, 코드는 `src/`, 실행은 `python run_preprocess.py`. 규칙을 바꾸면 문서도 같이 고친다.
- 분할은 `python run_splits.py`로 만든 `outputs/splits/*.csv`만 읽는다. 모델 코드에서 분할을 다시 만들지 않는다.
- 데이터(`dataset/`)는 재현성을 위해 레포에 올린다. 100MB 넘는 원본은 `.csv.gz`로만 올리고 원본 `.csv`는 `.gitignore`에 둔다. 생성 결과(`outputs/`)는 커밋하지 않는다. KAMP 원본 데이터 사용은 대회 규정상 허용됨.

