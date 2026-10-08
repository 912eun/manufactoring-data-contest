"""시뮬레이터 가상 데이터셋: 불량 예측 모델 학습용 라벨 데이터 생성. python -m src.simulator.sim_dataset [--train_days=N] [--val_days=N]

목적: 실측 불량이 드물어(라벨 52샷) 학습 데이터가 부족하므로, 최종 시뮬레이터 구성으로 라벨이 붙은 샷을 쌓는다.
설정 (2026-10-07, 생성 전 고정)
  구성   : src.simulator.testbed --v5와 같음 (월드 모델 v10 정상 공정값 + history matching v5 메커니즘 + 벤트 v2 날짜 간 누적, 10일마다 세트 교체)
  분할   : history matching 통과 세트를 seed 2027로 섞어 2/3 학습용, 1/3 검증용. 학습 하루는 학습용 세트만, 검증 하루는 검증용 세트만 뽑음
           → 검증은 '학습에서 못 본 메커니즘 크기'에서의 성능. 시드: 학습 SEED+700, 검증 SEED+800 (시험장 SEED, SEED+1과도 다름)
  하루   : 제품 프로필 세션 구조, 생산지시 교체, 습도 (twin.sim.generate_day)
  열     : 공정값 24 (FEATS), 현장 관측 가능 맥락 = since_restart(마지막 냉간 기동·생산지시 교체 후 샷 수, 300에서 자름),
           restart_order(그 재시작이 생산지시 교체면 1), rh_z(그날 습도 z), pos(세션 안 위치)
           추가 센서 관측값 (twin.sim.sensors, 잡음 포함; 센서 설치 시나리오 입력): sens_vent_gas(벤트 가스 압력 ← 막힘·가스 에피소드),
             sens_dew(건조기 이슬점 ← 건조 이상), sens_cavity(캐비티 압력 ← 에피소드 끝·설비 급변)
           정답: defect(아무 유형), type_<유형> 5종. 숨은 상태(벤트 막힘, 수분 구간, 설비 급변 사건)는 진단용으로만 저장(hid_*)하며 모델 입력 금지
결과: outputs/simulator/sim_data/<제품>_{train,val}.parquet
"""
import sys

import numpy as np
import pandas as pd

from src.config import FEATS, OUT_DIR, SEED
from src.simulator.day import run_day
from src.simulator.priors import PRIORS
from .policies import TYPES
from .testbed import contexts, make_day, world

OUT = OUT_DIR / "simulator" / "sim_data"
CTX_COLS = ["since_restart", "restart_order", "rh_z", "pos"]


def split_sets(ens):
    ids = np.array(sorted({e["set"] for e in ens}))
    np.random.default_rng(2027).shuffle(ids)
    cut = int(len(ids) * 2 / 3)
    return set(ids[:cut].tolist()), set(ids[cut:].tolist())


def generate(prod, ens, n_days, seed, v9, model, ctxs, stats):
    rng = np.random.default_rng(seed)
    parts, V = [], None
    for k in range(n_days):
        th = ens[rng.integers(len(ens))]
        if k % 10 == 0 or V is None:
            th_run = th; V, since_pm = rng.uniform(0, th["vent_rate"] * th["pm_interval"]), rng.uniform(0, th["pm_interval"])
        th = th_run
        if since_pm >= th["pm_interval"]:
            V, since_pm = 0.0, 0
        d = make_day(prod, th, rng, v9, model, ctxs, stats, V)
        n = len(d.X)
        vent = V + th["vent_rate"] * np.arange(n)
        V += th["vent_rate"] * n; since_pm += n
        rd = run_day(d, {})
        truth, sens = rd["_defect"], rd["_sensors"]
        df = pd.DataFrame(d.X, columns=FEATS)
        df["day"], df["set"], df["session"] = k, th["set"], d.session
        df["since_restart"] = np.minimum(d.since, 300)
        df["restart_order"] = ((d.restart_w != 1.0) & (d.since < 10 ** 6)).astype(int)
        df["rh_z"] = float(d.rh)
        df["pos"] = d.pos
        df["defect"] = truth.any(1).astype(int)
        for j, t in enumerate(TYPES):
            df[f"type_{t}"] = truth[:, j].astype(int)
        df["sens_vent_gas"], df["sens_dew"], df["sens_cavity"] = sens[:, 0], sens[:, 1], sens[:, 2]
        df["hid_vent"], df["hid_moist"], df["hid_a_event"] = vent, d.moist, d.a_event
        parts.append(df)
        if (k + 1) % 20 == 0:
            print(f"  {prod} {k + 1}/{n_days}일", flush=True)
    return pd.concat(parts, ignore_index=True)


def main(n_tr=200, n_va=60):
    from src.simulator.streams import ours, z_stats
    v9, model = world()
    stats = z_stats(ours())
    H = pd.read_csv(OUT_DIR / "simulator" / "v5" / "hm_accepted.csv")
    extra = [c for c in ("pm_interval", "lot_sd", "ep_len_max", "ep_len_min", "moist_len", "k_share") if c in H.columns]
    ens = H[["set"] + list(PRIORS) + extra].to_dict("records")
    tr_ids, va_ids = split_sets(ens)
    OUT.mkdir(parents=True, exist_ok=True)
    for prod in ("CN7", "RG3"):
        ctxs = contexts(prod)
        off = 0 if prod == "CN7" else 1
        for name, ids, nd, sd in (("train", tr_ids, n_tr, SEED + 700 + off), ("val", va_ids, n_va, SEED + 800 + off)):
            sub = [e for e in ens if e["set"] in ids]
            df = generate(prod, sub, nd, sd, v9, model, ctxs, stats)
            df.to_parquet(OUT / f"{prod}_{name}.parquet", index=False)
            print(f"{prod} {name}: {len(df):,}샷, 불량 {df['defect'].sum():,} ({df['defect'].mean():.2%}), 세트 {df['set'].nunique()}", flush=True)


if __name__ == "__main__":
    arg = lambda name, dft: int(next((a.split("=")[1] for a in sys.argv if a.startswith(f"--{name}=")), dft))
    main(arg("train_days", 200), arg("val_days", 60))
