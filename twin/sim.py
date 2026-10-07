"""실험 환경 (가상 사출기): 사출 공정 하루를 샷 단위로 생성한다.

구성 (docs/10a_simulator_history.md §2.2·§3. 제품 프로필을 주면 수준·잡음은 그 제품 실측에서 가져온다)
  보이는 값  : 24개 공정 변수. 세션(가동 구간)마다 설정 수준이 바뀌고, 세션 안에서는 작은 잡음 + 기록 해상도.
               수준·잡음·해상도는 CN7 실제 데이터(50샷 이상 세션 17개)에서 보정.
               재가동 후 금형 온도 예열, 설비 쪽 급변(A형 사건: 10/16 미성형 때의 변화량)을 넣는다.
  숨은 값    : 벤트 막힘 V(샷마다 누적, 청소 시 0), 재료 수분 M(건조 이상 구간). 사출기 값에는 반영하지 않는다
               (문헌: 벤트·수분은 사출기 요약값에 거의 안 보임 / 실제 데이터: 가스 샷의 공정값이 양품과 같음).
  불량 규칙  : 벤트 막힘 V가 높을수록 '가스 에피소드'(8~16샷) 시작 확률↑. 에피소드 중 가스, 끝무렵 벤트 미성형
               (갇힌 공기, RJG·가이드북 '금형 내 공기 저항'). 수분 구간·용융 온도·사출속도 수준이 높으면 가스↑ (Ascend, DuPont)
               급변 미성형 = A형 사건 샷 (계량·속도 급변) / 초기 불량 = 냉간 기동 직후
  추가 센서  : 벤트 가스 압력(≈V), 건조기 이슬점(≈M), 캐비티 압력(V·A형에 반응). 시나리오에서만 관측.
불량 규칙의 방향은 문헌, 크기는 가정이다. 결과는 '가정의 결과'로 해석한다.
"""
from dataclasses import dataclass, field, replace

import numpy as np

# ---------------------------------------------------------------- CN7 보정값 (실제 데이터, 50샷 이상 세션)
FEATS = ["Injection_Time", "Filling_Time", "Plasticizing_Time", "Cycle_Time", "Clamp_Close_Time", "Cushion_Position",
         "Plasticizing_Position", "Clamp_Open_Position", "Max_Injection_Speed", "Max_Screw_RPM", "Average_Screw_RPM",
         "Max_Injection_Pressure", "Max_Switch_Over_Pressure", "Max_Back_Pressure", "Average_Back_Pressure",
         "Barrel_Temperature_1", "Barrel_Temperature_2", "Barrel_Temperature_3", "Barrel_Temperature_4",
         "Barrel_Temperature_5", "Barrel_Temperature_6", "Hopper_Temperature", "Mold_Temperature_3", "Mold_Temperature_4"]
MEDIAN = np.array([9.57, 4.45, 16.84, 59.52, 7.12, 653.42, 68.49, 647.99, 55.5, 30.7, 29.24, 141.8, 136.7, 37.9, 59.6,
                   275.9, 275.3, 275.0, 270.3, 255.0, 230.0, 65.7, 24.6, 27.8])
SESSION_SD = np.array([.4264, .5477, .3282, 3.4581, .0218, .0671, .9244, .9726, 9.3405, .1054, .03, 3.029, 6.7575, 5.064,
                       2.2709, 2.4235, .0931, 0, .1202, 4.6734, 4.689, 3.3465, 5.4341, 8.6377])
WITHIN_MAD = np.array([.0148, .0148, .0371, .0297, 0, 0, .0148, 0, .1483, .1483, 0, .1482, .2965, .2965, .1483, .4448,
                       .4448, .2965, .9637, .2965, .2965, .4448, .593, .593])
RES = np.array([.01] * 8 + [.1, .1, .01] + [.1] * 13)
RES[7] = 4.01
# 10/16 05:55 급변(미성형 3샷)에서 관측된 변화량 = A형 사건의 효과
A_SHIFT = dict(Injection_Time=-.12, Filling_Time=-.13, Cycle_Time=-.08, Cushion_Position=-.01, Max_Injection_Speed=5.3,
               Max_Injection_Pressure=-.3, Max_Switch_Over_Pressure=.4, Max_Back_Pressure=-.7, Average_Back_Pressure=-.4)
CYCLE = [c for c in FEATS if "Temperature" not in c and c not in ("Clamp_Open_Position", "Average_Screw_RPM")]
IDX = {c: i for i, c in enumerate(FEATS)}


@dataclass
class Params:
    # 하루 구조 (실제 CN7: 세션 길이 중앙값 314, 사분위 125~463, 사이클 약 60초)
    shots_per_day: int = 1300
    session_median: float = 314.0
    session_sigma: float = 0.6            # 세션 길이 로그정규 σ
    warm_tau: float = 120.0               # 금형 온도 예열 시정수 (샷). 실제 긴 세션 금형 T 안정화 중앙값 161샷
    cold_deficit: float = 2.5             # 냉간 기동 시 금형 온도 부족분 (°C), 실제 세션 초기-안정 차 −2~−6
    warm_deficit: float = 0.8             # 온간 재시작 시
    # 숨은 상태
    vent_rate: float = 6e-4               # 샷당 벤트 막힘 증가 (V=1까지 약 2,500샷)
    vent_init_max: float = 0.6            # 하루 시작 V ~ U(0, 이 값)
    moist_rate: float = 1 / 4000          # 건조 이상 시작 확률 (샷당)
    moist_len: float = 120.0              # 건조 이상 평균 길이 (샷)
    a_rate: float = 1 / 2500              # A형(설비 급변) 사건 시작 확률 (샷당)
    blip_rate: float = 0.08               # 불량과 무관한 일시 튐 (샷당, 사이클 변수 하나). 실제 양품 경보율(약 5%)에 맞춰 보정
    blip_scale: float = 8.0               # 튐 크기 (그 변수 세션 안 잡음 단위)
    tweak_rate: float = 1 / 150           # 세션 안 설정 미세 조정 (샷당, 사이클 변수 하나의 수준 계단 이동)
    tweak_scale: float = 0.15             # 계단 크기 (세션 간 표준편차 단위)
    a_len_max: int = 4
    a_scale: float = 1.0                  # A형 변화량 배율 (고장 강도 실험, Tennessee Eastman식 강도 단계)
    # 불량 확률 (방향은 문헌, 크기는 가정)
    # 가스 에피소드: V가 높을수록 시작 확률↑ (벤트 침착물은 서서히 쌓이고 불량은 갑자기 나타남, CIRP 2021)
    ep_max: float = 0.004                 # V가 충분히 높을 때 샷당 에피소드 시작 확률
    ep_v0: float = 0.8
    ep_k: float = 10.0
    ep_len_min: int = 8
    ep_len_max: int = 16
    ep_gas: float = 0.45                  # 에피소드 중 가스 확률
    ep_short: float = 0.35                # 에피소드 끝 ep_tail샷의 벤트 미성형 확률 (갇힌 공기가 가장 많을 때)
    ep_tail: int = 3
    gas_base: float = 0.0015              # 에피소드 밖 가스 (산발)
    gas_moist: float = 0.08               # 수분 구간 추가 확률
    gas_temp_beta: float = 0.6            # 세션 용융 온도 수준(z) 1당 로짓 증가
    gas_speed_beta: float = 0.4           # 세션 사출속도 수준(z) 1당 로짓 증가
    speed_offset: float = 0.0             # 사출속도 설정을 세션 간 표준편차 몇 배만큼 높게 운영 (조건 실험용)
    temp_offset: float = 0.0              # 용융(배럴 1) 온도 설정 이동, 같은 단위
    a_short: float = 0.8                  # A형 사건 샷의 미성형 확률
    startup_p0: float = 0.04              # 냉간 기동 직후 초기 불량 확률
    startup_tau: float = 30.0
    base_p: float = 0.0005                # 원인 불명 산발 불량
    # 비용 (가정)
    c_inspect: float = 1.0
    c_escape: float = 30.0
    c_clean: float = 20.0                 # 벤트 청소 (정지·작업)
    c_dry: float = 10.0                   # 건조기 점검
    retro_buffer: int = 10                # 최종검사 전이라 뒤늦게 검사할 수 있는 직전 샷 수
    # 제품 프로필 (2026-10-07, twin/profile.py): 설정 수준·세션 간 편차·해상도·세션 길이·실측 잔차 풀.
    # 있으면 세션 안 잡음을 정규분포 대신 실측 잔차(24변수 묶음, 실측 세션의 연속 구간)로 만들고 인위적 튐·미세 조정은 끈다
    # (정규 잡음은 실측의 '대부분 그대로 + 해상도 단위 변화' 형태를 못 만들어 급변이 실측의 17~30배였음, bench/twin_gate.py)
    profile: dict | None = None
    # 공정값 밖 요인 (2026-10-07, 데이터에서 확인된 방향을 메커니즘으로 넣음 — 09 문서)
    order_rate: float = 0.0               # 샷당 생산지시 교체 확률 (실측 1,000샷당 4.3~6.4회 → bench.lab에서 0.005). 교체 시
                                          #   세션 남은 구간의 설정 수준이 다시 맞춰지고(계단), 초기형 불량 위험이 냉간 기동처럼 다시 오름
    order_startup: float = 1.0            # 교체 시 초기형 위험 = startup_p0 × 이 값 (냉간 기동 대비). bench.lab에서 0.1로 보정
    order_level_sd: float = 0.03          # 교체 시 설정 수준 재조정 크기 (세션 간 SD 단위). 실측: CN7·RG3 세션 안 로트 교체 19건의
                                          #   전후 30샷 중앙값 차이가 0~0.04 SD (2026-10-07). 처음 가정 0.5는 오경보 간격(ARL0) 16샷을 만들어 수정
    rh_z: float | None = None             # 그날 습도 z (None이면 하루마다 N(0,1)). 수분 이상·산발 가스 발생률 × rh_rr^z
    order_moist: float = 0.0              # 생산지시 교체 시 건조 이상 구간 시작 확률 × rh_rr^z (새 재료 로트 흡습·건조 부족:
                                          #   Ascend 기술 자료, 건조 가이드 '노출 펠릿 30분 안 재흡습'). history matching wave 2에서 추가
    k_share: float = 0.0                  # 산발 가스 위험의 이 비율만큼 벤트 미성형 위험에도 더함 (공통 원인: 재료·수분이 가스와 미성형을 함께. RG3 가스-미성형 근접 11/22)
    lot_sd: float = 0.0                   # 로트별 불량 성향 (로그정규 SD). 생산지시 교체·하루 시작마다 새 배율, 가스·벤트 미성형·산발 확률에 곱함
                                          #   (2026-10-07: 실측 로트 불량률 분포가 시뮬보다 로트 간 퍼짐 큼 — analysis/lot_dispersion.py)
    rh_rr: float = 1.0                    # 습도 1SD당 배율 (로트 분석 1.30 → bench.lab에서 사용)


# 파라미터 무작위화 범위 (domain randomization). 학습용과 평가용(범위 밖)을 나눈다.
RAND_TRAIN = dict(vent_rate=(3e-4, 9e-4), moist_rate=(1 / 8000, 1 / 2000), a_rate=(1 / 5000, 1 / 1500),
                  ep_max=(0.002, 0.008), ep_v0=(0.65, 0.95), ep_gas=(0.35, 0.75), ep_short=(0.2, 0.5),
                  startup_p0=(0.02, 0.08))
RAND_TEST = dict(vent_rate=(9e-4, 1.8e-3), moist_rate=(1 / 2000, 1 / 1000), a_rate=(1 / 1500, 1 / 800),
                 ep_max=(0.002, 0.008), ep_v0=(0.65, 0.95), ep_gas=(0.35, 0.75), ep_short=(0.2, 0.5),
                 startup_p0=(0.02, 0.08))


def sample_params(rng, ranges=RAND_TRAIN, base: Params | None = None) -> Params:
    base = base or Params()
    return replace(base, **{k: float(rng.uniform(*v)) for k, v in ranges.items()})


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


@dataclass
class Day:
    """행동과 무관한 외생 부분을 미리 만든 하루. 숨은 V와 불량은 정책(청소)에 따라 step에서 정해진다."""
    p: Params
    X: np.ndarray                  # (n, 24) 관측 공정값
    session: np.ndarray
    pos: np.ndarray                # 세션 내 위치
    cold: np.ndarray               # 그 세션이 냉간 기동인지
    a_event: np.ndarray            # A형 사건 샷
    lotf: np.ndarray               # 로트별 불량 성향 배율
    since: np.ndarray              # 마지막 재시작(냉간 기동 또는 생산지시 교체) 후 샷 수 (없으면 큰 값)
    restart_w: np.ndarray          # 그 재시작의 초기형 위험 배율
    order: np.ndarray              # 생산지시 교체 샷
    rh: float                      # 그날 습도 z
    moist: np.ndarray              # 건조 이상 구간
    gas_logit_level: np.ndarray    # 세션 수준(온도·속도)에 따른 가스 로짓 가산
    u: np.ndarray                  # (n, 6) 공통 난수: 가스, 벤트 미성형, A 미성형, 초기, 산발, 에피소드 시작
    ep_len: np.ndarray             # 그 샷에서 에피소드가 시작되면 쓸 길이
    noise_sensor: np.ndarray       # (n, 3) 추가 센서 잡음
    v0: float
    score: np.ndarray = field(default=None)   # 세션 적응형 급변 점수 (관측값만으로 계산)


def generate_day(rng, p: Params) -> Day:
    n = p.shots_per_day
    pr = p.profile
    med, ssd, res = (pr["median"], pr["session_sd"], pr["res"]) if pr else (MEDIAN, SESSION_SD, RES)
    s_med, s_sig = (pr["session_median"], pr["session_sigma"]) if pr else (p.session_median, p.session_sigma)
    # 세션 나누기
    lens = []
    while sum(lens) < n:
        lens.append(max(20, int(rng.lognormal(np.log(s_med), s_sig))))
    lens[-1] -= sum(lens) - n
    session = np.repeat(np.arange(len(lens)), lens)
    pos = np.concatenate([np.arange(L) for L in lens])
    cold = np.repeat(np.array([i == 0 for i in range(len(lens))]), lens)   # 하루 첫 세션 = 냉간 기동
    # 세션 수준: 실제 세션 간 표준편차로 설정 수준 이동 (대부분 변수가 세션 간 차이로 움직임, η² 높음)
    level = med + rng.normal(0, 1, (len(lens), 24)) * ssd
    scale = np.maximum(WITHIN_MAD, RES / 3)
    if pr:
        X = level[session] + empirical_noise(rng, pr, lens)
    else:
        X = level[session] + rng.normal(0, 1, (n, 24)) * scale
    cyc = [IDX[c] for c in CYCLE]
    # 세션 안 설정 미세 조정: 계단 이동이 세션 끝까지 유지 (프로필 사용 시 끔: 실측 잔차에 포함)
    for t0 in np.where(rng.random(n) < (0 if pr else p.tweak_rate))[0]:
        j = rng.choice(cyc)
        end = t0 + np.searchsorted(session[t0:], session[t0], side="right")
        X[t0:end, j] += rng.normal() * p.tweak_scale * max(SESSION_SD[j], RES[j])
    # 불량과 무관한 일시 튐
    for t0 in np.where(rng.random(n) < (0 if pr else p.blip_rate))[0]:
        j = rng.choice(cyc)
        X[t0, j] += rng.choice([-1, 1]) * rng.exponential(p.blip_scale) * max(scale[j], RES[j])
    # 생산지시 교체: 세션 남은 구간 설정 수준 재조정 + 재시작 시계
    order = rng.random(n) < p.order_rate
    order[pos == 0] = False
    since = np.where(cold, pos, 10 ** 6).astype(float)
    restart_w = np.where(cold, 1.0, 0.0)            # 재시작 종류별 초기형 위험 배율 (냉간 1, 교체 order_startup)
    for t0 in np.where(order)[0]:
        end = t0 + np.searchsorted(session[t0:], session[t0], side="right")
        X[t0:end] += rng.normal(0, 1, 24) * p.order_level_sd * ssd
        since[t0:end] = np.arange(end - t0)
        restart_w[t0:end] = p.order_startup
    # 로트별 불량 성향: 하루 시작과 생산지시 교체마다 새 배율
    lot_id = np.cumsum(order) 
    lotf = np.exp(rng.normal(0, p.lot_sd, lot_id.max() + 1) - p.lot_sd ** 2 / 2)[lot_id] if p.lot_sd > 0 else np.ones(n)
    # 금형 온도 예열
    deficit = np.where(cold, p.cold_deficit, p.warm_deficit) * np.exp(-pos / p.warm_tau)
    for c in ("Mold_Temperature_3", "Mold_Temperature_4"):
        X[:, IDX[c]] -= deficit * (1 + 0.2 * rng.normal())
    # A형 사건 (설비 급변)
    a_event = np.zeros(n, bool)
    starts = np.where(rng.random(n) < p.a_rate)[0]
    for s in starts:
        a_event[s:s + rng.integers(1, p.a_len_max + 1)] = True
    for c, d in A_SHIFT.items():
        X[a_event, IDX[c]] += p.a_scale * d * rng.uniform(0.7, 1.3, a_event.sum())
    X = np.round(X / res) * res
    # 건조 이상 구간 (습도가 높은 날 더 자주)
    rh = float(rng.normal()) if p.rh_z is None else float(p.rh_z)
    hum = p.rh_rr ** rh
    moist = np.zeros(n, bool)
    for s in np.where(rng.random(n) < p.moist_rate * hum)[0]:
        moist[s:s + int(rng.exponential(p.moist_len)) + 1] = True
    for s in np.where(order & (rng.random(n) < p.order_moist * hum))[0]:
        moist[s:s + int(rng.exponential(p.moist_len)) + 1] = True
    zl = lambda c: (level[:, IDX[c]] - med[IDX[c]]) / max(ssd[IDX[c]], 1e-9)
    zt, zs = zl("Barrel_Temperature_1"), zl("Max_Injection_Speed")
    gas_level = (p.gas_temp_beta * (zt + p.temp_offset) + p.gas_speed_beta * (zs + p.speed_offset))[session]
    d = Day(p=p, X=X, session=session, pos=pos, cold=cold, a_event=a_event, lotf=lotf, since=since, order=order, rh=rh, restart_w=restart_w, moist=moist, gas_logit_level=gas_level,
            u=rng.random((n, 6)), ep_len=rng.integers(int(p.ep_len_min), int(round(p.ep_len_max)) + 1, n), noise_sensor=rng.normal(0, 1, (n, 3)), v0=float(rng.uniform(0, p.vent_init_max)))
    d.score = adaptive_score(d.X, d.session, res=res)
    return d


def empirical_noise(rng, pr: dict, lens) -> np.ndarray:
    """세션마다 실측 잔차 풀에서 같은 세션의 연속 구간(24변수 묶음)을 통째로 가져온다.
    그 길이만큼 남은 실측 세션이 없으면 가장 긴 구간들을 이어 붙인다.
    (30샷 블록 이어 붙이기는 경계마다 잔차 수준이 끊겨 사출속도 규칙 경고가 실측의 18배였음)"""
    pool, remain = pr["resid"], pr["remain"]
    out = []
    for L in lens:
        segs, need = [], L
        while need > 0:
            cand = np.where(remain >= need)[0]
            if len(cand) == 0:
                cand = np.where(remain == remain.max())[0]
            s0 = int(rng.choice(cand))
            k = min(need, int(remain[s0]))
            segs.append(pool[s0:s0 + k]); need -= k
        out.append(np.concatenate(segs))
    return np.concatenate(out)


def adaptive_score(X: np.ndarray, session: np.ndarray, win: int = 30, min_hist: int = 20, res=None) -> np.ndarray:
    """세션 적응형 급변 점수: 사이클 변수별 |값 − 직전 30샷 중앙값| / max(MAD, 기록 해상도)의 최댓값.
    직전 이력 20샷 미만이면 0 (판정 불가). 팀원 AE의 '세션 기준 비율'과 같은 역할의 단순 버전."""
    cols = [IDX[c] for c in CYCLE]
    out = np.zeros(len(X))
    for s in np.unique(session):
        ix = np.where(session == s)[0]
        Z = X[np.ix_(ix, cols)]
        for t in range(min_hist, len(ix)):
            h = Z[max(0, t - win):t]
            med = np.median(h, 0)
            mad = np.maximum(np.median(np.abs(h - med), 0) * 1.4826, (RES if res is None else res)[cols])
            out[ix[t]] = np.max(np.abs(Z[t] - med) / mad)
    return out


def episode_start_prob(p: Params, V: float) -> float:
    return p.ep_max * _sigmoid(p.ep_k * (V - p.ep_v0))


def defect_probs(d: Day, t: int, V: float, moist_t: bool | None = None, ep_left: int = 0) -> np.ndarray:
    """샷 t의 [가스, 벤트 미성형, 급변 미성형, 초기 불량, 산발] 확률. ep_left = 진행 중 에피소드의 남은 샷 수(0이면 없음)."""
    p = d.p
    m = d.moist[t] if moist_t is None else moist_t
    lvl = _sigmoid(d.gas_logit_level[t]) * 2          # 세션 온도·속도 수준 배율 (평균 1)
    lf = d.lotf[t]
    g_spor = (p.gas_base * p.rh_rr ** d.rh * lvl + p.gas_moist * m) * lf
    g = p.ep_gas * (ep_left > 0) * lvl * lf + g_spor
    s = p.ep_short * (0 < ep_left <= p.ep_tail) * lf + p.k_share * g_spor
    a = p.a_short * d.a_event[t]
    su = p.startup_p0 * np.exp(-d.since[t] / p.startup_tau) * d.restart_w[t]
    return np.array([min(g, 1), min(s, 1), a, su, p.base_p * lf])


DEFECT_TYPES = ["gas", "short_vent", "short_machine", "startup", "sporadic"]


def sensors(d: Day, t: int, V: float, moist_t: bool | None = None, ep_left: int = 0) -> np.ndarray:
    """추가 센서 (시나리오에서만 관측): 벤트 가스 압력(막힘 V + 에피소드 중 상승), 건조기 이슬점, 캐비티 압력(정규화)."""
    e = d.noise_sensor[t]
    m = d.moist[t] if moist_t is None else moist_t
    return np.array([V + 0.5 * (ep_left > 0) + 0.08 * e[0], 1.0 * m + 0.15 * e[1],
                     -1.0 * (0 < ep_left <= d.p.ep_tail) - 1.5 * d.a_event[t] + 0.1 * e[2]])
