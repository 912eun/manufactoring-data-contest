"""물리 관계 기반 회귀 (그레이박스): 식의 형태는 사출 물리에서, 계수는 데이터에서. python -m src.simulator.physics [monthout|world|all]

목적 (2026-10-08, 결과 보기 전 고정)
  (a) 탐지: 물리식 잔차를 이상 점수로 쓰는 검출기 2종 (bench/detectors.py Physics, PhysicsAdaptive)
  (b) 시뮬레이터: 월드 모델 v10 정상 공정값이 물리 관계를 지키는지 확인 + 조건 실험(온도·속도 설정 이동)을 물리식으로 전파
      (bench/wm_lab.py --conditions)

식 (제품별, Huber 회귀, 로그 공간. T = 온도 °C, 위치 mm, 속도 mm/s — 단위는 가이드북 기준이고 RPM·배압 기록 문제는 docs/02)
  F1 충전 시간   log Filling_Time        ~ log Max_Injection_Speed + log Plasticizing_Position + Cushion_Position
                 물리: 충전 시간 ≈ 스트로크 / 속도 → 속도 계수 ≈ −1 (압력 제한에 걸리면 0 쪽으로)
  F2 사출 시간   log Injection_Time      ~ log Filling_Time
                 물리: 사출 시간 = 충전 + 가압 구간 → 충전 계수 > 0
  F3 사출 압력   log Max_Injection_Pressure   ~ log Max_Injection_Speed + T_melt + T_mold
  F4 절환 압력   log Max_Switch_Over_Pressure ~ 같은 입력
                 물리: 멱법칙 유체 ΔP ∝ η(T)·Q^n, η ∝ exp(−β·T) → 속도 계수 n ∈ (0, 1), 용융 온도 계수 −β < 0, 금형 온도 계수 < 0
                 (데이터: 사출 압력이 142~144에서 막혀 있음 = 압력 제한 운전 가능성 → 계수가 0 쪽으로 줄 수 있음)
  F5 가소화 시간 log Plasticizing_Time   ~ log Plasticizing_Position + log Max_Screw_RPM + Average_Back_Pressure + T_melt
                 물리: 계량 시간 ≈ 계량 거리 / 회수 속도, 회수 속도 ∝ RPM, 배압↑ → 느려짐 → 위치 계수 > 0, RPM 계수 ≈ −1, 배압 계수 > 0
  T_melt = 배럴 1~3 평균 (채널 방향은 가이드북으로 확정 불가 — docs 변수표), T_mold = 금형 3·4 평균
  학습 데이터에 거의 변하지 않는 입력(표준편차 < 기록 해상도)은 그 제품 식에서 뺀다 (식별 불가).

검증 1 monthout: 비라벨 정제 샷만(라벨 미사용), 달마다 그 달을 빼고 학습 → 그 달 예측 R². 같은 데이터·같은 절차의
  docs/05 §4 선형 Huber(조건 변수 14개)와 비교. 판정(사전): 물리식이 압력·가소화 대상에서 선형보다 높은 R²면 "외삽에 유리".
검증 2 world: 월드 모델 v10(시험장 최종 구성과 같은 문맥·생성)으로 제품당 20일 정상 공정값을 만들고(불량 신호 없음),
  같은 식을 (i) 실측 대회 기간 세션(~10/20, 문맥 출처)과 (ii) 생성값에 각각 맞춘다.
  두 방식: pooled(원값) / within(세션 중앙값을 뺀 세션 안 변동, 상수항 없음).
  판정(사전): 실측에서 세션 부트스트랩 90% 구간이 0을 포함하지 않는 계수만 대상. 생성값 계수가 같은 부호 + 크기 0.5~2배면 일치.
검증 3 steps (2026-10-08 추가, 조건 실험 결과를 본 뒤 순환 논리 확인용으로 추가 — 판정 전 고정):
  조건 실험의 물리 전파는 검출기와 같은 계수를 써서 '물리 일관 변경 → 물리 잔차 경고 없음'이 정의상 성립한다.
  그래서 실측의 실제 사출속도 설정 변경이 그 계수를 따르는지 본다.
  설정 변경 = 같은 세션 안에서 직전 20샷과 직후 20샷의 사출속도 중앙값 차이 ≥ 2 mm/s이고, 직후 20샷의 사출속도 MAD가 해상도 이하
  (계단이 유지됨, 10/16 급변처럼 1~3샷 튀는 것과 구분). 같은 변경은 40샷 안에 하나만. 라벨 불량 ±10샷 제외. 실측 흐름 전체(비라벨·라벨·외삽).
  보고: 변경마다 실측 Δlog 충전시간 vs 물리식 예측(속도 계수 × Δlog 속도), 변경 후 30샷 모델별 경고율.
결과: outputs/simulator/physics_{monthout,world,steps}.csv
"""
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor

from src.config import FEATS, OUT_DIR, SEED

OUT = OUT_DIR / "simulator"
MELT = ["Barrel_Temperature_1", "Barrel_Temperature_2", "Barrel_Temperature_3"]
MOLD = ["Mold_Temperature_3", "Mold_Temperature_4"]
# 대상: [(입력 이름, 변환)]. 변환 log = 로그, lin = 그대로
EQS = {
    "Filling_Time": [("Max_Injection_Speed", "log"), ("Plasticizing_Position", "log"), ("Cushion_Position", "lin")],
    "Injection_Time": [("Filling_Time", "log")],
    "Max_Injection_Pressure": [("Max_Injection_Speed", "log"), ("T_melt", "lin"), ("T_mold", "lin")],
    "Max_Switch_Over_Pressure": [("Max_Injection_Speed", "log"), ("T_melt", "lin"), ("T_mold", "lin")],
    "Plasticizing_Time": [("Plasticizing_Position", "log"), ("Max_Screw_RPM", "log"), ("Average_Back_Pressure", "lin"), ("T_melt", "lin")],
}
TARGETS = list(EQS)
# docs/05 §4 선형 Huber 결과 (같은 월 제외 절차) — 비교 기준
LINEAR_05 = {("CN7", "Filling_Time"): 0.90, ("RG3", "Filling_Time"): 0.84, ("CN7", "Plasticizing_Time"): 0.28, ("RG3", "Plasticizing_Time"): 0.47,
             ("CN7", "Max_Injection_Pressure"): 0.42, ("RG3", "Max_Injection_Pressure"): -16.3,
             ("CN7", "Max_Switch_Over_Pressure"): 0.43, ("RG3", "Max_Switch_Over_Pressure"): -13.2}


def derived(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    X["T_melt"], X["T_mold"] = X[MELT].mean(1), X[MOLD].mean(1)
    return X


def design(X: pd.DataFrame, target: str, use: list) -> np.ndarray:
    cols = []
    for c, tr in EQS[target]:
        if c not in use:
            continue
        v = X[c].to_numpy(float)
        cols.append(np.log(np.maximum(v, 1e-6)) if tr == "log" else v)
    return np.column_stack(cols) if cols else np.zeros((len(X), 0))


def resolution(x: np.ndarray) -> float:
    u = np.unique(np.round(x[np.isfinite(x)], 6))
    d = np.diff(u)
    d = d[d > 0]
    return float(d.min()) if len(d) else 1.0


class PhysicsModel:
    """제품 하나의 물리식 묶음. fit(df) → resid(df): 대상별 로그 잔차 (샷 × 5), 샷마다 독립."""

    def fit(self, df: pd.DataFrame, within_session: np.ndarray | None = None):
        X = derived(df)
        self.use, self.m, self.coef, self.res = {}, {}, {}, {}
        for t in TARGETS:
            use = [c for c, _ in EQS[t] if X[c].std() >= resolution(X[c].to_numpy(float))]
            A, y = design(X, t, use), np.log(np.maximum(X[t].to_numpy(float), 1e-6))
            if within_session is not None:                                    # 세션 중앙값 빼기, 상수항 없음
                A = A - pd.DataFrame(A).groupby(within_session).transform("median").to_numpy()
                y = y - pd.Series(y).groupby(within_session).transform("median").to_numpy()
            ok = np.isfinite(y) & np.isfinite(A).all(1)
            m = HuberRegressor(max_iter=1000, fit_intercept=within_session is None)
            if A.shape[1]:
                sd = A[ok].std(0); sd[sd == 0] = 1
                try:
                    m.fit(A[ok] / sd, y[ok])
                except ValueError:                                            # Huber 수렴 실패(부트스트랩 표본 일부) → 최소제곱으로 대체
                    Z = np.column_stack([A[ok] / sd, np.ones(ok.sum())]) if m.fit_intercept else A[ok] / sd
                    b = np.linalg.lstsq(Z, y[ok], rcond=None)[0]
                    m.coef_, m.intercept_ = (b[:-1], b[-1]) if m.fit_intercept else (b, 0.0)
                m.coef_ = m.coef_ / sd                                        # 척도 맞춰 수렴 안정화 후 원 척도로
            else:
                m.coef_, m.intercept_ = np.zeros(0), float(np.median(y[ok]))
            self.use[t], self.m[t] = use, m
            self.coef[t] = dict(zip(use, m.coef_))
            self.res[t] = resolution(X[t].to_numpy(float)) / max(float(np.median(X[t])), 1e-6)   # 로그 공간 해상도 ≈ 상대 해상도
        return self

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        X = derived(df)
        out = {}
        for t in TARGETS:
            A = design(X, t, self.use[t])
            out[t] = (A @ self.m[t].coef_ if A.shape[1] else 0) + self.m[t].intercept_
        return pd.DataFrame(out, index=df.index)

    def resid(self, df: pd.DataFrame) -> np.ndarray:
        y = np.log(np.maximum(df[TARGETS].to_numpy(float), 1e-6))
        return y - self.predict(df).to_numpy()

    def propagate(self, X: np.ndarray, d_temp_melt: float = 0.0, d_log_speed: float = 0.0, cols=FEATS) -> np.ndarray:
        """조건 실험: 용융 온도(배럴 1~3)를 d_temp_melt °C, 사출속도를 log로 d_log_speed만큼 옮기고 물리식 계수로 대상 변수를 함께 옮긴다.
        (F1 → F2 순서로 충전 시간 변화가 사출 시간에 전달)"""
        X = X.copy()
        ix = {c: i for i, c in enumerate(cols)}
        for c in MELT:
            X[:, ix[c]] += d_temp_melt
        X[:, ix["Max_Injection_Speed"]] *= np.exp(d_log_speed)
        dlog = {}
        for t in ("Filling_Time", "Max_Injection_Pressure", "Max_Switch_Over_Pressure", "Plasticizing_Time"):
            c = self.coef[t]
            dlog[t] = c.get("Max_Injection_Speed", 0.0) * d_log_speed + c.get("T_melt", 0.0) * d_temp_melt
        dlog["Injection_Time"] = self.coef["Injection_Time"].get("Filling_Time", 0.0) * dlog["Filling_Time"]
        for t, v in dlog.items():
            X[:, ix[t]] *= np.exp(v)
        return X


# ---------------------------------------------------------------- 검증 1: 달 제외 외삽
def r2(y, p):
    return 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)


def monthout():
    u = pd.read_parquet(OUT_DIR / "data" / "unlabeled_shots.parquet")
    u = u[u["setting_ok"]].sort_values("ts")
    rows = []
    for prod, g in u.groupby("product"):
        mon = g["ts"].dt.to_period("M")
        for t in TARGETS:
            ys, ps = [], []
            for mth in mon.unique():
                tr, te = g[mon != mth], g[mon == mth]
                if len(te) < 50:
                    continue
                pm = PhysicsModel().fit(tr)
                ys.append(np.log(te[t].to_numpy(float))); ps.append(pm.predict(te)[t].to_numpy())
            y, p = np.concatenate(ys), np.concatenate(ps)
            pm = PhysicsModel().fit(g)
            rows.append({"product": prod, "target": t, "physics_R2": r2(y, p), "linear_R2_docs05": LINEAR_05.get((prod, t), np.nan),
                         "inputs_used": ",".join(pm.use[t]), "coef_all_months": "; ".join(f"{k}={v:+.3g}" for k, v in pm.coef[t].items())})
    r = pd.DataFrame(rows)
    (OUT_DIR / "factors").mkdir(parents=True, exist_ok=True)
    r.to_csv(OUT_DIR / "factors" / "physics_monthout.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 120)
    print("[검증 1] 달 제외 외삽 R² (물리식 vs docs/05 선형)"); print(r.round(3).to_string(index=False))
    return r


# ---------------------------------------------------------------- 검증 2: 월드 모델 생성값의 물리 일관성
N_WORLD_DAYS, N_BOOT = 20, 200


def world_sessions(prod, n_days, seed):
    from src.simulator.streams import ours, to_raw, z_stats
    from src.simulator.testbed import contexts, gen_sessions, world
    from src.simulator import mechanism as T
    from src.simulator.profile import load as load_profile
    from dataclasses import replace
    v9, model = world()
    stats = z_stats(ours())
    ctxs = contexts(prod)
    pr = load_profile(OUT_DIR / "simulator" / f"profile_{prod}.npz")
    rng = np.random.default_rng(seed)
    parts, off = [], 0
    for _ in range(n_days):
        d = T.generate_day(rng, replace(T.Params(), profile=pr, order_rate=0.005))
        lens = np.bincount(d.session).tolist()
        X = to_raw(np.concatenate(gen_sessions(v9, model, ctxs, lens, rng)), stats, prod, quantize=True)
        X["session"] = d.session + off; off += d.session.max() + 1
        parts.append(X)
    return pd.concat(parts, ignore_index=True)


def real_sessions(prod):
    """월드 모델 문맥 출처와 같은 데이터·세션 정의 (bench.sim.ours, ~10/20). 2026-10-08 수정: 처음에 30분 간격 세션으로
    대회 기간 근처만 잡았더니 CN7 세션이 4개뿐이라 세션 부트스트랩이 성립하지 않음 → 문맥과 같은 정의로 (결과 보기 전 수정)"""
    from src.simulator.streams import ours
    df = ours()
    return df[(df["product"] == prod) & (df["ts"] < "2020-10-21")].copy()


def coefs(df, within):
    sess = df["session"].to_numpy()
    pm = PhysicsModel().fit(df[FEATS], within_session=sess if within else None)
    return {(t, c): v for t in TARGETS for c, v in pm.coef[t].items()}


def boot(df, within, rng):
    ss = df["session"].unique()
    out = []
    for _ in range(N_BOOT):
        pick = rng.choice(ss, len(ss))
        b = pd.concat([df[df["session"] == s].assign(session=i) for i, s in enumerate(pick)], ignore_index=True)
        out.append(coefs(b, within))
    return pd.DataFrame(out)


def world_check():
    rows = []
    rng = np.random.default_rng(SEED)
    for prod in ("CN7", "RG3"):
        real = real_sessions(prod)
        real = real[real.groupby("session")["session"].transform("size") >= 40]
        sim = world_sessions(prod, N_WORLD_DAYS, SEED + 900 + (0 if prod == "CN7" else 1))
        sim = sim[sim.groupby("session")["session"].transform("size") >= 40]
        print(f"{prod}: 실측 {len(real):,}샷 {real['session'].nunique()}세션 / 생성 {len(sim):,}샷 {sim['session'].nunique()}세션", flush=True)
        for within in (False, True):
            cr, cs = coefs(real, within), coefs(sim, within)
            br = boot(real, within, rng)
            for k, v in cr.items():
                lo, hi = (np.nanpercentile(br[k], 5), np.nanpercentile(br[k], 95)) if k in br else (np.nan, np.nan)
                sv = cs.get(k, np.nan)
                sig = np.isfinite(lo) and (lo > 0 or hi < 0)
                ratio = sv / v if v != 0 else np.nan
                rows.append({"product": prod, "mode": "within" if within else "pooled", "target": k[0], "input": k[1], "real": v, "real_5%": lo, "real_95%": hi,
                             "sim": sv, "ratio": ratio, "real_sig": sig, "agree": bool(sig and np.isfinite(ratio) and 0.5 <= ratio <= 2)})
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "physics_world.csv", index=False)
    pd.set_option("display.width", 250)
    print("[검증 2] 월드 모델 생성값 vs 실측: 물리식 계수"); print(r.round(4).to_string(index=False))
    sig = r[r["real_sig"]]
    print("\n실측 유의 계수 중 일치:", sig.groupby(["product", "mode"])["agree"].agg(["sum", "size"]).to_string())
    return r


def steps():
    from src.simulator import detectors as det
    from src.simulator.real_eval import shot_stream
    s = shot_stream()
    rows, warn = [], []
    names = ["speed_rule", "physics_ad", "final_ae"]
    for prod, g in s.groupby("product"):
        g = g.reset_index(drop=True)
        dets = {n: det.load(n, prod) for n in names}
        pm = dets["physics_ad"].pm
        W = {n: np.nan_to_num(d.score(g[FEATS], g["session"].to_numpy()) > d.thr) for n, d in dets.items()}
        bad = np.zeros(len(g), bool)
        for i in np.where(g["y"] == 1)[0]:
            bad[max(0, i - 10):i + 11] = True
        v = g["Max_Injection_Speed"].to_numpy(float); f = g["Filling_Time"].to_numpy(float)
        for ss, ix in g.groupby("session").indices.items():
            last = -10 ** 9
            for k in range(20, len(ix) - 30):
                if k - last < 40:
                    continue
                a, b = ix[k - 20:k], ix[k:k + 20]
                dv = np.median(v[b]) - np.median(v[a])
                if abs(dv) < 2 or np.median(np.abs(v[b] - np.median(v[b]))) > 0.1 or bad[ix[k - 20:k + 30]].any():
                    continue
                last = k
                dl = np.log(np.median(v[b]) / np.median(v[a]))
                rows.append({"product": prod, "ts": g.loc[ix[k], "ts"], "speed_before": np.median(v[a]), "speed_after": np.median(v[b]),
                             "dlog_fill_real": np.log(np.median(f[b]) / np.median(f[a])),
                             "dlog_fill_physics": pm.coef["Filling_Time"].get("Max_Injection_Speed", 0) * dl,
                             **{f"warn30_{n}": float(W[n][ix[k:k + 30]].mean()) for n in names},
                             **{f"warn_before30_{n}": float(W[n][ix[k - 20:k]].mean()) for n in names}})
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "physics_steps.csv", index=False)
    pd.set_option("display.width", 250)
    print("[검증 3] 실측 사출속도 설정 변경"); print(r.round(3).to_string(index=False))
    if len(r):
        print(r.groupby("product")[[c for c in r.columns if c.startswith("warn")]].mean().round(3).T.to_string())
    return r


def main(step="all"):
    OUT.mkdir(parents=True, exist_ok=True)
    if step in ("monthout", "all"):
        monthout()
    if step in ("world", "all"):
        world_check()
    if step in ("steps", "all"):
        steps()


if __name__ == "__main__":
    main(next((a for a in sys.argv[1:] if not a.startswith("--")), "all"))
