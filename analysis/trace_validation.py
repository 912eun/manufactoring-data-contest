"""시뮬레이터 예측 검증 (trace-driven, Kleijnen et al. 1998식): 실제 운영 기록을 넣은 메커니즘 위험이 실제 라벨 불량을 앞에 세우나. python -m analysis.trace_validation

설정 (2026-10-07, 결과 보기 전 고정)
  입력 (실측 그대로): CN7·RG3 정제 샷의 세션 구조, 생산지시(lot) 교체 시점, 하루 첫 세션 = 냉간 기동, 시간별 상대습도(울산 재분석, 학습 분할 기준 z)
                     세션별 배럴 1 온도·사출속도 수준(가스 로짓 가산, twin과 같은 방식). 공정값으로 불량을 직접 판단하지 않음
  메커니즘        : twin/sim.py 불량 규칙 + history matching 통과 세트 117개 (bench.history_match), 생산지시 교체 시 초기형·수분, 습도 배율
  위험 점수       : 날짜별로 Day를 만들어 숨은 상태(벤트 막힘 시작값, 수분 구간, 설비 급변, 에피소드)를 200번 무작위로 뽑고
                     (매번 앙상블 세트 하나), twin.policy.run_day(정비 없음)의 샷별 불량 여부 평균 = 그 샷의 불량 확률
  평가            : 라벨 샷만. 블록(30분 간격)별 Recall@10% + 원형 순열 p(2,000회). 보간(제공 라벨)과 외삽(10/27~)을 따로, 제품별
                     유형별(초기허용불량·가스·미성형) 검사 포함 수도 보고
  판정            : p < 0.05면 '운영 기록 기반 메커니즘 위험이 실제 불량 시점을 예측'
사후 수정 v2 (첫 결과 확인 후, 2026-10-07): 실측 → 메커니즘 대응 버그 수정. 날짜 경계로 하루를 나눠 자정을 넘긴 세션이 '냉간 기동'이 되고,
  세션 시작과 겹친 생산지시 교체(실측 교체의 절반)를 빠뜨렸음 (예: 10/27 초기허용불량 5샷이 교체 직후인데 위험 0).
  → 재시작 = (a) 2시간 이상 정지 후 세션 시작(냉간, 배율 1) (b) 생산지시가 바뀐 세션 시작 또는 세션 안 교체(배율 order_startup).
  v1 결과는 outputs/bench/trace_validation_v1.csv로 보존
--v2: 벤트 v2 앙상블. 막힘 시작값 = 정비 주기 안 정상상태 U(0, 속도 × 정비 주기). 결과 trace_validation_v2.csv
결과: outputs/bench/trace_validation.csv
"""
import numpy as np
import pandas as pd

from src.config import FEATS, OUT_DIR, SEED
from src.metrics import inclusion_prob
from twin import sim as T
from twin.policy import run_day
from twin.priors import PRIORS
from twin.profile import load as load_profile

N_MC = 200
IB, IS = FEATS.index("Barrel_Temperature_1"), FEATS.index("Max_Injection_Speed")


def day_from_real(g, p, rng, rh_z, v0=None):
    """실측 하루(g: 시간순 샷)로 Day 구성. 숨은 상태는 무작위."""
    n = len(g)
    sess = pd.factorize(g["session"])[0]
    pos = g.groupby(sess).cumcount().to_numpy()
    cold = g["cold"].to_numpy()                                      # 2시간 이상 정지 뒤 세션 (v2)
    new_lot = g["new_lot"].to_numpy() & ~cold                        # 생산지시 교체 (세션 시작 포함, v2)
    since = np.full(n, 10 ** 6, float)
    restart_w = np.zeros(n)
    for t0 in np.where(cold & (pos == 0))[0]:
        end = t0 + np.searchsorted(sess[t0:], sess[t0], side="right")
        since[t0:end] = np.arange(end - t0); restart_w[t0:end] = 1.0
    for t0 in np.where(new_lot)[0]:
        end = t0 + np.searchsorted(sess[t0:], sess[t0], side="right")
        since[t0:end] = np.arange(end - t0); restart_w[t0:end] = p.order_startup
    a_event = np.zeros(n, bool)
    for s0 in np.where(rng.random(n) < p.a_rate)[0]:
        a_event[s0:s0 + rng.integers(1, p.a_len_max + 1)] = True
    hum = p.rh_rr ** rh_z
    moist = np.zeros(n, bool)
    for s0 in np.where(rng.random(n) < p.moist_rate * hum)[0]:
        moist[s0:s0 + int(rng.exponential(p.moist_len)) + 1] = True
    for s0 in np.where(new_lot & (rng.random(n) < p.order_moist * hum))[0]:
        moist[s0:s0 + int(rng.exponential(p.moist_len)) + 1] = True
    pr = p.profile
    lev = g.groupby(sess)[["Barrel_Temperature_1", "Max_Injection_Speed"]].transform("median").to_numpy()
    zt = (lev[:, 0] - pr["median"][IB]) / max(pr["session_sd"][IB], 1e-9)
    zs = (lev[:, 1] - pr["median"][IS]) / max(pr["session_sd"][IS], 1e-9)
    gas_level = p.gas_temp_beta * zt + p.gas_speed_beta * zs
    lot_id = np.cumsum(new_lot | (cold & (pos == 0)))
    lotf = np.exp(rng.normal(0, p.lot_sd, lot_id.max() + 1) - p.lot_sd ** 2 / 2)[lot_id] if p.lot_sd > 0 else np.ones(n)
    d = T.Day(p=p, X=np.zeros((n, 24)), session=sess, pos=pos, cold=cold, a_event=a_event, lotf=lotf, since=since, restart_w=restart_w,
              order=new_lot, rh=float(rh_z), moist=moist, gas_logit_level=gas_level, u=rng.random((n, 6)),
              ep_len=rng.integers(p.ep_len_min, p.ep_len_max + 1, n), noise_sensor=rng.normal(0, 1, (n, 3)), v0=float(rng.uniform(0, p.vent_init_max)) if v0 is None else v0)
    d.score = np.zeros(n)
    return d


def main():
    from bench.sim import ours
    from src.config import data_file
    df = ours()
    w = pd.read_csv(data_file("external/weather/ulsan_2020_hourly.csv"), parse_dates=["time"]).set_index("time")["relative_humidity_2m"]
    rh_all = df["ts"].dt.floor("h").map(w)
    mu, sd = rh_all.mean(), rh_all.std()
    import sys
    v5 = "--v5" in sys.argv
    v2 = "--v2" in sys.argv or v5
    src = OUT_DIR / "twin" / ("v5/hm_accepted.csv" if v5 else "v2/hm_accepted.csv" if v2 else "hm_accepted.csv")
    H = pd.read_csv(src)
    extra = [c for c in ("pm_interval", "lot_sd", "ep_len_max", "ep_len_min", "moist_len", "k_share") if c in H.columns]
    ens = H[list(PRIORS) + extra].to_dict("records")
    rng = np.random.default_rng(SEED)
    out = []
    for prod, g in df.groupby("product"):
        g = g.sort_values("ts").reset_index(drop=True)
        pr = load_profile(OUT_DIR / "twin" / f"profile_{prod}.npz")
        g["date"] = g["ts"].dt.date
        gap = g["ts"].diff().dt.total_seconds()
        g["cold"] = (gap.isna() | (gap > 7200)).groupby(g["session"]).transform("first")
        g["new_lot"] = g["lot"].ne(g["lot"].shift()) & g["lot"].shift().notna()
        risk = np.zeros(len(g))
        for day, gd in g.groupby("date"):
            if not gd["y"].notna().any():
                continue                                                   # 라벨이 있는 날만
            rh_z = float(((gd["ts"].dt.floor("h").map(w).mean()) - mu) / sd)
            acc = np.zeros(len(gd))
            for _ in range(N_MC):
                th = dict(ens[rng.integers(len(ens))]); pm = th.pop("pm_interval", None)
                p = T.replace(T.Params(), profile=pr, **th)
                d = day_from_real(gd, p, rng, rh_z, rng.uniform(0, p.vent_rate * pm) if pm else None)
                acc += run_day(d, {}, rng)["_defect"].any(1)
            risk[gd.index] = acc / N_MC
        g["risk"] = risk
        lab = g[g["y"].notna()].copy()
        lab["period"] = np.where(lab["ts"] >= "2020-10-27", "외삽", "보간")
        lab["block"] = (lab["ts"].diff().dt.total_seconds() / 60 > 30).cumsum()
        for per, b in lab.groupby("period"):
            parts = [(inclusion_prob(x["risk"].to_numpy(), 0.10), x["y"].to_numpy().astype(int), x["reason"].fillna("").to_numpy())
                     for _, x in b.groupby("block") if len(x) >= 10]
            bad = sum(y.sum() for _, y, _ in parts)
            if bad == 0:
                continue
            found = sum((pi * y).sum() for pi, y, _ in parts)
            null = np.array([sum((pi * np.roll(y, rng.integers(len(y)))).sum() for pi, y, _ in parts) for _ in range(2000)])
            byr = {}
            for pi, y, rs in parts:
                for r_, v in zip(rs[y == 1], pi[y == 1]):
                    byr.setdefault(r_, []).append(v)
            out.append({"product": prod, "period": per, "defects": int(bad), "Recall@10%": found / bad,
                        "perm_p": (1 + (null >= found - 1e-12).sum()) / 2001,
                        "유형별(검사 포함/전체)": {k: f"{np.sum(v):.1f}/{len(v)}" for k, v in byr.items()}})
    t = pd.DataFrame(out)
    t.to_csv(OUT_DIR / "bench" / ("trace_validation_v5.csv" if v5 else "trace_validation_v2.csv" if v2 else "trace_validation.csv"), index=False)
    pd.set_option("display.width", 220)
    print("[예측 검증: 운영 기록 기반 메커니즘 위험 → 실제 라벨 불량]"); print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
