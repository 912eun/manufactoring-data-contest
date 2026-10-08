"""규칙 정책과 하루 실행기. 같은 Day(공통 난수)에 정책만 바꿔 돌려 공정하게 비교한다.

정책 파라미터
  thr          : 세션 적응형 급변 점수 경보 임계 (경보 샷은 검사)
  r_rand       : 무작위 검사 비율
  startup_n    : 냉간 기동 후 처음 n샷 검사 (가동 초기 규칙)
  retro_n      : 불량 확인 시 직전 n샷 소급 검사 + 이후 n샷 검사 (최대 retro_buffer)
  clean_k      : 최근 clean_win샷 안에서 가스·벤트 미성형이 k건 확인되면 벤트 청소 (0이면 안 함)
  clean_every  : 정기 벤트 청소 간격 (샷, 0이면 안 함)
  vent_thr / dew_thr : 추가 센서가 있을 때 벤트 가스 압력 / 이슬점 임계 → 청소 / 건조 점검 (None이면 안 씀)
  sensor_insp  : (벤트 가스 압력 임계, 캐비티 압력 임계) — 추가 센서 경보 샷을 검사 (청소 없이). None이면 안 씀
  rand_rh      : 무작위 검사 비율에 곱할 습도 배율 밑 (r_rand × rand_rh^그날 습도 z). 1이면 습도 무관
  startup_n 은 냉간 기동뿐 아니라 생산지시 교체 후에도 적용 (2026-10-07: d.since 사용)
"""
import numpy as np

from .mechanism import DEFECT_TYPES, Day, defect_probs, episode_start_prob, sensors

B_TYPES = (0, 1)   # 가스, 벤트 미성형: 벤트·건조 점검 대상


def run_day(d: Day, pol: dict, rng=None) -> dict:
    p = d.p
    rng = rng or np.random.default_rng(0)
    n = len(d.score)
    thr, r_rand = pol.get("thr", np.inf), pol.get("r_rand", 0.0)
    startup_n, retro_n = pol.get("startup_n", 0), min(pol.get("retro_n", 0), p.retro_buffer)
    clean_k, clean_win, clean_every = pol.get("clean_k", 0), pol.get("clean_win", 200), pol.get("clean_every", 0)
    vent_thr, dew_thr = pol.get("vent_thr"), pol.get("dew_thr")
    sensor_insp = pol.get("sensor_insp")
    r_rand = r_rand * pol.get("rand_rh", 1.0) ** d.rh
    rand_u = rng.random(n)

    V = d.v0
    ep_left = 0
    moist = d.moist.copy()
    defect = np.zeros((n, 5), bool)
    sens = np.zeros((n, 3))
    inspected = np.zeros(n, bool)
    forward_until = -1
    found_b = []                     # 확인된 B형 불량 시각
    cleans, dries, last_clean, last_dry = [], [], 0, -10 ** 9
    first_b_defect, first_response = None, None

    def inspect(i):
        if inspected[i]:
            return False
        inspected[i] = True
        return defect[i].any()

    for t in range(n):
        if ep_left == 0 and d.u[t, 5] < episode_start_prob(p, V):
            ep_left = int(d.ep_len[t])
        defect[t] = d.u[t, :5] < defect_probs(d, t, V, moist[t], ep_left)
        sens[t] = sensors(d, t, V, moist[t], ep_left)          # 추가 센서 관측값 기록 (난수 소비 없음, 결과 불변)
        if defect[t, list(B_TYPES)].any() and first_b_defect is None:
            first_b_defect = t
        hit = False
        s_alarm = False
        if sensor_insp is not None:
            ss = sensors(d, t, V, moist[t], ep_left)
            s_alarm = (ss[0] > sensor_insp[0]) or (ss[2] < sensor_insp[1])
        if (d.score[t] > thr) or (rand_u[t] < r_rand) or (d.since[t] < startup_n) or (t <= forward_until) or s_alarm:
            hit = inspect(t)
        if hit:
            found = [t] + [i for i in range(max(0, t - retro_n), t) if inspect(i)]
            forward_until = t + retro_n
            for i in found:
                if defect[i, list(B_TYPES)].any():
                    found_b.append(t)
        found_b = [x for x in found_b if t - x < clean_win]
        do_clean = (clean_k and len(found_b) >= clean_k) or (clean_every and t - last_clean >= clean_every)
        if vent_thr is not None or dew_thr is not None:
            s = sensors(d, t, V, moist[t], ep_left)
            if vent_thr is not None and s[0] > vent_thr:
                do_clean = True
            if dew_thr is not None and s[1] > dew_thr and t - last_dry > 100:
                end = t + 1
                while end < n and moist[end]:
                    end += 1
                moist[t + 1:end] = False          # 건조 점검: 진행 중인 건조 이상 구간 종료
                dries.append(t)
                last_dry = t
        if do_clean and t - last_clean > 20:
            V, ep_left = 0.0, 0
            cleans.append(t)
            last_clean = t
            found_b = []
            if first_b_defect is not None and first_response is None:
                first_response = t
        V += p.vent_rate
        ep_left = max(ep_left - 1, 0)

    esc = defect.any(1) & ~inspected
    n_def = defect.any(1).sum()
    cost = p.c_inspect * inspected.sum() + p.c_escape * esc.sum() + p.c_clean * len(cleans) + p.c_dry * len(dries)
    out = {"shots": n, "defects": int(n_def), "escaped": int(esc.sum()), "inspected": int(inspected.sum()),
           "cleans": len(cleans), "dries": len(dries), "cost": float(cost),
           "response_delay": (first_response - first_b_defect) if first_response is not None else np.nan}
    for k, name in enumerate(DEFECT_TYPES):
        out[f"n_{name}"] = int(defect[:, k].sum())
        out[f"found_{name}"] = int((defect[:, k] & inspected).sum())
    out["_defect"], out["_inspected"], out["_sensors"] = defect, inspected, sens
    return out
