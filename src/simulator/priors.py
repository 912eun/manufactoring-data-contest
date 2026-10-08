"""실험 환경(가상 사출기) 불량 메커니즘 파라미터의 사전 범위와 실측 요약통계 목표 (2026-10-07, history matching 전 고정).

방법: history matching (Vernon, Goldstein & Bower 2010; Craig et al. 1997)과 Kennedy & O'Hagan(2001)의 모델 불일치 개념.
  사전 범위에서 파라미터 세트를 뽑아 시뮬레이션 → 요약통계 → 비타당도 I = |sim − obs| / sqrt(관측분산 + 불일치분산 + 시뮬레이션분산)
  모든 목표에서 I < 3인 세트만 '타당한 세트'로 남긴다. 이후 실험은 타당한 세트 전체(앙상블)로 돌린다.

사전 범위 (분포, 근거) — 하루 1,300샷 기준
  vent_rate    로그균등 1/30,000 ~ 1/550 /샷 : 벤트 막힘 수준 1까지 550샷(CIRP JMST 2021 실험의 측정 구간) ~ 3만 샷(정비 가이드: 깨끗한 수지 수만 샷)
  ep_max       로그균등 0.001 ~ 0.01        : 막힘이 높을 때 가스 에피소드 시작 확률 (가정, 넓게)
  ep_v0        균등 0.5 ~ 0.95              : 에피소드가 잦아지는 막힘 수준 (가정)
  ep_gas       균등 0.2 ~ 0.8               : 에피소드 중 가스 확률 (가정)
  ep_short     균등 0.1 ~ 0.6               : 에피소드 끝 벤트 미성형 확률 (RJG·가이드북: 갇힌 공기 → 미성형, 크기 가정)
  gas_base     로그균등 2e-4 ~ 5e-3         : 산발 가스 (가정)
  moist_rate   로그균등 1/20,000 ~ 1/1,000   : 건조 이상 시작 확률 (정량 자료 없음, 넓게)
  gas_moist    로그균등 0.01 ~ 0.2          : 건조 이상 중 가스 확률 (열경화 사례 스크랩 3%↔22~26%를 상한 참고)
  a_rate       로그균등 1/20,000 ~ 1/1,000   : 설비 급변 (정량 자료 없음)
  startup_p0   로그균등 0.01 ~ 0.3          : 기동 직후 불량 확률 (업계: 기동 후 버리는 개수 10~50개를 상한 참고)
  startup_tau  균등 10 ~ 76 샷              : 초기 불량 감쇠 (특허: 열평형 ≥ 10샷, KAMP #56 온도 안정화 76샷)
  order_startup 로그균등 0.05 ~ 1.0         : 생산지시 교체 시 초기형 위험 (냉간 기동 대비, 가정)
  rh_rr        균등 1.06 ~ 1.63            : 습도 1SD당 배율 (다른 제품 694로트 RR 1.30의 95% 구간)
  order_moist  로그균등 0.02 ~ 0.8          : [wave 2 추가] 생산지시 교체 시 건조 이상 시작 확률 (가정, 넓게)

경위: wave 1(400세트, order_moist 없음)에서 타당한 세트 127개. 그러나 교체 후 집중 오즈비(중앙값 1.4 vs 목표 3.3)와
  습도 RR(1.07 vs 1.30)이 체계적으로 낮았고, 오즈비 ≥ 2.5는 초기형이 70% 이상인 세트에서만 나와 가스 비중과 양립하지 않았다.
  실측에서는 가스도 교체 직후에 몰린다(CN7 4/11, RG3 8/22) → '교체 → 가스' 경로가 모델에 없음(모델 불일치).
  문헌(새 재료 로트 흡습·건조 부족 → 은줄·가스)에 근거해 order_moist를 추가하고 같은 목표로 wave 2를 돌린다.

실측 요약통계 목표 (obs, 관측 SD, 불일치 SD)
  log 로트 불량률 중앙값  log(0.010), 0.10, 0.50 : 원본 1,361로트 ERR 중앙값 1.0% (ERR 신뢰도 낮아 불일치 크게)
  가스 포함 불량 비중     0.673, 0.065, 0.10    : 라벨 52샷 중 35 (CN7 11+2, RG3 22)
  초기 불량 비중          0.096, 0.041, 0.05    : 초기허용불량 5/52
  가스-미성형 동반 비율   0.606, 0.085, 0.10    : 가스 샷 중 ±10샷 안 미성형 (CN7 9/11, RG3 11/22)
  log 교체 후 집중 오즈비 log(3.3), 0.45, 0.30  : 불량의 교체 후 50샷 비율 vs 양품 (CN7 45% vs 18%, RG3 31% vs 13%)
  log 습도 로트 RR        log(1.30), 0.11, 0.10 : 로트 Poisson 회귀 (09 문서)
  주의: 라벨은 불량이 몰린 구간이라 비중·동반 통계는 '불량 조건부'로만 쓰고, 불량률은 원본 로트 ERR을 쓴다.
"""
import numpy as np

PRIORS = {
    "vent_rate": ("log", 1 / 30000, 1 / 550), "ep_max": ("log", 0.001, 0.01), "ep_v0": ("lin", 0.5, 0.95),
    "ep_gas": ("lin", 0.2, 0.8), "ep_short": ("lin", 0.1, 0.6), "gas_base": ("log", 2e-4, 5e-3),
    "moist_rate": ("log", 1 / 20000, 1 / 1000), "gas_moist": ("log", 0.01, 0.2), "a_rate": ("log", 1 / 20000, 1 / 1000),
    "startup_p0": ("log", 0.01, 0.3), "startup_tau": ("lin", 10, 76), "order_startup": ("log", 0.05, 1.0), "rh_rr": ("lin", 1.06, 1.63),
    "order_moist": ("log", 0.02, 0.8),
}
TARGETS = {
    "log_lot_rate": (np.log(0.010), 0.10, 0.50), "gas_share": (0.673, 0.065, 0.10), "startup_share": (0.096, 0.041, 0.05),
    "gas_near_short": (0.606, 0.085, 0.10), "log_order_or": (np.log(3.3), 0.45, 0.30), "log_rh_rr": (np.log(1.30), 0.11, 0.10),
}


def sample(rng, n: int) -> list[dict]:
    """라틴 하이퍼큐브로 n개 세트."""
    k = len(PRIORS)
    u = (rng.permuted(np.tile(np.arange(n), (k, 1)), axis=1).T + rng.random((n, k))) / n
    out = []
    for row in u:
        d = {}
        for (name, (kind, lo, hi)), x in zip(PRIORS.items(), row):
            d[name] = float(np.exp(np.log(lo) + x * (np.log(hi) - np.log(lo)))) if kind == "log" else float(lo + x * (hi - lo))
        out.append(d)
    return out


# 벤트 v2 (2026-10-07, 예측 검증 후): 실측 불량이 가동 후반에 몰리지 않음(CN7 p 0.26, RG3 p 0.98) → 하루 안 누적·매일 초기화 구조 반증.
#   문헌(정비 1만~5만 샷, 수지에 따라 수천~수만 샷)대로 며칠에 걸쳐 쌓이고 정비 때 초기화. 막힘 속도 범위를 문헌 쪽으로 좁힘
PRIORS_V2 = {**PRIORS, "vent_rate": ("log", 1 / 30000, 1 / 2000), "pm_interval": ("lin", 10000, 50000)}


def sample_v2(rng, n):
    global PRIORS
    keep = PRIORS
    PRIORS = PRIORS_V2
    try:
        return sample(rng, n)
    finally:
        PRIORS = keep


# v3 (2026-10-07, analysis/lot_dispersion.py 후): 로트별 불량 성향 + 로트 분포 목표 3개, 로트 불량률 중앙값 목표를 정제값으로
#   실측(KAMP 원본 다른 제품 18개, 855로트, ERR ≤ 샷 수, 50샷 이상): 불량 0 로트 0.193 (사분위 0.087~0.388), 로그 불량률 SD 1.346 (1.040~1.487),
#   불량률 중앙값 0.72% (0.54~1.76%), 과분산 4.53 (2.97~19.0). 허용 오차 = 제품 사이 퍼짐(사분위 범위 / 1.35)
PRIORS_V3 = {**PRIORS_V2, "lot_sd": ("lin", 0.0, 1.5)}
TARGETS_V3 = {**TARGETS, "log_lot_rate": (np.log(0.0072), np.log(0.0176 / 0.0054) / 1.35, 0.10),
              "zero_frac": (0.193, (0.388 - 0.087) / 1.35, 0.05), "lot_lograte_sd": (1.346, (1.487 - 1.040) / 1.35, 0.10),
              "log_overdisp": (np.log(4.53), np.log(19.0 / 2.97) / 1.35, 0.20)}


def sample_v3(rng, n):
    global PRIORS
    keep = PRIORS
    PRIORS = PRIORS_V3
    try:
        return sample(rng, n)
    finally:
        PRIORS = keep


# v4 (2026-10-07, 가스 시간 구조 확인 후): 실측 가스는 CN7 12샷 묶음 1개(에피소드, p < 0.001) + RG3 대부분 단발(무작위와 같음, p 0.62).
#   고정값이던 에피소드 길이·수분 구간 길이를 사전 범위로 풀고, '3샷 이상 묶음에 속한 가스 비율'(CN7 12/13 + RG3 8/22 = 20/35 = 0.57)을 목표로 추가
PRIORS_V4 = {**PRIORS_V3, "ep_len_max": ("log", 2, 16), "moist_len": ("log", 10, 200)}
TARGETS_V4 = {**TARGETS_V3, "gas_clustered": (0.571, 0.084, 0.10)}


def sample_v4(rng, n):
    global PRIORS
    keep = PRIORS
    PRIORS = PRIORS_V4
    try:
        out = sample(rng, n)
    finally:
        PRIORS = keep
    for d in out:
        d["ep_len_min"] = 1
    return out


# v4b (같은 정의로 맞춤): 로트 = 생산지시 구간(시뮬레이터 내부 로트), 실측도 크기 맞춘 로트(100~400샷, 12개 제품 270로트)로
#   불량 0 로트 0.314 (0.158~0.430), 로그 불량률 SD 1.092 (0.909~1.276), 불량률 중앙값 1.08% (0.86~1.47%), 과분산 3.46 (2.41~4.92)
TARGETS_V4B = {**TARGETS_V4, "log_lot_rate": (np.log(0.0108), np.log(0.0147 / 0.0086) / 1.35, 0.10),
               "zero_frac": (0.314, (0.430 - 0.158) / 1.35, 0.05), "lot_lograte_sd": (1.092, (1.276 - 0.909) / 1.35, 0.10),
               "log_overdisp": (np.log(3.46), np.log(4.92 / 2.41) / 1.35, 0.20)}


# v5 (가스-미성형 동반 확인 후): 산발 가스 위험의 k_share 비율을 벤트 미성형에도 (공통 원인). 목표는 v4b와 같음
PRIORS_V5 = {**PRIORS_V4, "k_share": ("log", 0.01, 1.0)}


def sample_v5(rng, n):
    global PRIORS
    keep = PRIORS
    PRIORS = PRIORS_V5
    try:
        out = sample(rng, n)
    finally:
        PRIORS = keep
    for d in out:
        d["ep_len_min"] = 1
    return out
