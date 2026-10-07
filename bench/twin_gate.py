"""실험 환경(twin/sim.py) 현실성 기준. python -m bench.twin_gate

twin = 불량이 드물어 실측으로 못 하는 실험(모델·정책·조건)을 위한 데이터·배경지식 기반 가상 사출기.
bench.sim gate(학습형 월드 모델)와 같은 기준을 적용한다.

경위
  1차 (기본 Params, 정규 잡음): G1 1.00, G2 AE 0.60·speed_rule 1.38, iforest 0, G3 급변 30배 → 미통과
  튐 파라미터 재보정 시도: 튐을 줄여도 급변 6배 이상 → 원인은 정규 잡음(특히 Max_Screw_RPM 3.4% vs 실측 0.36%).
    실측은 '대부분 그대로 + 해상도 단위 변화'라 정규 잡음으로 못 만듦 → 제품 프로필(실측 잔차 블록) 도입 (twin/profile.py)
  프로필 1차 (30샷 블록 이어 붙이기): CN7 급변 1.47 통과, 그러나 speed_rule 경고 18배·AE 0 → 블록 경계의 잔차 수준 끊김
    → 시뮬레이션 세션마다 실측 세션의 연속 구간을 통째로 사용 (마지막 구조 변경, 확인 구간을 여러 번 본 점은 한계로 기록)
설정 (2026-10-07, 프로필 결과 보기 전 고정)
  프로필 기준 : 첫 라벨 이전에서 탐지 모델 학습 30일을 뺀 구간 (CN7 2,237샷, RG3 8,548샷)
  확인 구간   : 첫 라벨 이후 실측 (CN7 10/16~, RG3 10/21~), 60샷 이상 세션, 라벨 불량 ±10샷 제외
  시뮬레이션 : 하루 1,300샷 × 40일, 정비 없음, 불량 샷 ±10샷 제외. CN7은 기본(정규 잡음)과 프로필 둘 다, RG3는 프로필
  G1 흔들림 / G2 경고율(탐지 모델 3종, 그 제품 학습 30일로 학습) / G3 급변율(|Δ| > 프로필 기준 구간 실측 99.9%)
  통과 = G1·G3·G2(AE, speed_rule)가 0.5~2배. iforest는 실측 경고가 수십 건 이하라 보고만
결과: outputs/bench/twin_gate.csv
"""
import numpy as np
import pandas as pd
from dataclasses import replace

from src.config import FEATS, OUT_DIR, SEED
from twin import sim as T
from twin.policy import run_day
from twin.profile import load as load_profile
from . import detectors as det
from .run import OUT, shot_stream

CYC = det.CYCLE
N_DAYS, START = 40, 20
SEL = ["G1_spread", "G3_jump", "G2_ae", "G2_speed_rule"]


def prep(g):
    g = g.reset_index(drop=True)
    g["session"] = det.sessions_of(g["ts"])
    g = g[g.groupby("session")["ts"].transform("size") >= 60].reset_index(drop=True)
    bad = np.zeros(len(g), bool)
    for i in np.where(g["y"] == 1)[0]:
        bad[max(0, i - 10):i + 11] = True
    return g[FEATS], g["session"].to_numpy(), ~bad


def ok_mask(sess, keep):
    return keep & (pd.Series(sess).groupby(sess).cumcount().to_numpy() >= START)


def stats(X, sess, keep, dets, dthr):
    ok = ok_mask(sess, keep)
    sp = X[CYC].groupby(sess).transform(lambda v: (v - v.median()).abs().median() * 1.4826)
    spread = pd.DataFrame(sp.to_numpy(), columns=CYC)[ok].groupby(sess[ok]).first().median()
    jump = (X[CYC].groupby(sess).diff().abs() > dthr).any(axis=1).to_numpy()[ok]
    warn = {n: np.nan_to_num(m.score(X[FEATS], sess) > m.thr)[ok] for n, m in dets.items()}
    return {"spread": spread, "jump": jump.mean(), **{f"warn_{n}": w.mean() for n, w in warn.items()}, "n": int(ok.sum())}


def sim_set(p, seed=SEED):
    rng = np.random.default_rng(seed)
    Xs, S, K, off = [], [], [], 0
    for _ in range(N_DAYS):
        d = T.generate_day(rng, p)
        D = run_day(d, {})["_defect"].any(1)
        b = np.zeros(len(D), bool)
        for i in np.where(D)[0]:
            b[max(0, i - 10):i + 11] = True
        Xs.append(pd.DataFrame(d.X, columns=T.FEATS)); S.append(d.session + off); K.append(~b); off += d.session.max() + 1
    X, sess, keep = pd.concat(Xs, ignore_index=True), np.concatenate(S), np.concatenate(K)
    long = pd.Series(sess).groupby(sess).transform("size").to_numpy() >= 60
    return X[long].reset_index(drop=True), sess[long], keep[long]


def main():
    s = shot_stream()
    rows = []
    for prod in ("CN7", "RG3"):
        g = s[s["product"] == prod]
        first = g.loc[g["y"].notna(), "ts"].min()
        pr = load_profile(OUT_DIR / "twin" / f"profile_{prod}.npz")
        Xr, sr, kr = prep(g[g["ts"] < first - pd.Timedelta(days=det.TRAIN_DAYS)])
        dthr = Xr[CYC].groupby(sr).diff().abs()[ok_mask(sr, kr)].quantile(0.999)
        dets = {n: det.load(n, prod) for n in det.REGISTRY}
        real = stats(*prep(g[g["ts"] >= first]), dets, dthr)
        sims = {"프로필(실측 잔차)": replace(T.Params(), profile=pr)}
        if prod == "CN7":
            sims = {"기본(정규 잡음)": T.Params(), **sims}
        for name, p in sims.items():
            st = stats(*sim_set(p), dets, dthr)
            r = {"product": prod, "sim": name, "real_shots": real["n"], "sim_shots": st["n"],
                 "G1_spread": float((st["spread"] / real["spread"].replace(0, np.nan)).median()), "G3_jump": st["jump"] / real["jump"]}
            for n in dets:
                rw = real[f"warn_{n}"]
                r[f"G2_{n}"] = st[f"warn_{n}"] / rw if rw > 0 else np.nan
                r[f"real_warn_{n}_%"], r[f"sim_warn_{n}_%"] = 100 * rw, 100 * st[f"warn_{n}"]
            r["real_jump_%"], r["sim_jump_%"] = 100 * real["jump"], 100 * st["jump"]
            r["pass"] = all(np.isfinite(r[k]) and 0.5 <= r[k] <= 2 for k in SEL)
            rows.append(r)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "twin_gate.csv", index=False)
    pd.set_option("display.width", 250)
    print(t.set_index(["product", "sim"]).T.to_string())


if __name__ == "__main__":
    main()
