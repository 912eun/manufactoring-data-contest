"""가상 사출기 시험장 (보고서 4.2·4.3.2·4.5). python -m src.simulator.testbed [--days=150] [--models=...] [--tag=...] | --conditions | --export

구성 (2026-10-07, 결과 보기 전 고정)
  정상 공정값 : world.v10 (iter 2000; 같은 공장 다른 사출기 13대로 학습, 처음 보는 설비에서 현실성 기준 통과). 미세조정 없음
                세션마다 CN7·RG3 대회 제공 기간(~10/20) 실측 세션의 앞 32샷을 문맥으로 주고 그 세션 길이만큼 생성
                z → 원값: bench.sim.z_stats, 기록 해상도 반올림, 설정값 유지 규칙(HOLD_CONST)
  세션 구조·숨은 상태·불량 확률: twin.sim.generate_day (제품 프로필 세션 길이, 생산지시 교체 0.005/샷, 습도)
                + history matching v5 통과 156세트. 10일마다 세트 하나, 벤트 막힘은 날짜 사이에 이어 가고 정비 주기마다 초기화.
                twin이 만든 공정값 X는 버리고 월드 모델 값으로 교체
  불량 신호 (공정값에 더함)
    설비 급변(A형)   : 10/16 실측 변화량 A_SHIFT × U(0.7, 1.3)
    재료·수분형      : 건조 이상 구간(교체 시 포함) 동안 계량 시간 + k·s, 절환 압력 ± k·s (s = 그 세션 생성값의 robust SD, k ~ U(0.5, 1.5) 구간마다)
                       근거: RG3 미성형 실측(계량 시간·위치), Zenodo 17240390(재료 변화 → 계량 시간·절환 압력)
    벤트·가스 에피소드: 공정값 신호 없음 (캐비티·벤트 센서로만 감지, twin.sim.sensors)
  실험: E1 유형별 '그 샷~다음 2샷 안 경고' 비율, E2 정책 P0~P4(같은 검사량 무작위 대비, 하루·세트 부트스트랩), E4 ARL0
  --conditions: 세션 중간 설정 변경 실험 (보고서 4.5.2), --export: 대시보드용 가상 하루
결과: outputs/simulator/wm_v5_[tag_]{models,policies,gain,arl}.csv
"""
import sys
from dataclasses import replace

import numpy as np
import pandas as pd
import torch

from src.config import FEATS, OUT_DIR, SEED
from src.simulator import mechanism as T
from src.simulator.day import run_day
from src.simulator.priors import PRIORS
from src.simulator.profile import load as load_profile
from . import detectors as det
from .policies import POL, TYPES, TYPE_KO, run_pol

N_DAYS = 60
OUT = OUT_DIR / "simulator"
CTX = 32
PT, SOP = FEATS.index("Plasticizing_Time"), FEATS.index("Max_Switch_Over_Pressure")


def world():
    import src.world.v10  # noqa: F401  (v9 모듈을 v10 설정으로)
    from src.world import v9
    v9.HOLD_CONST = True
    return v9, v9.load9(2000)


def contexts(prod, before=None):
    """CN7·RG3 대회 제공 기간 세션(≥ 40샷)의 앞 32샷 (z), 해상도 r.
    before: 이 시각 이전에 끝나는 세션만 (2026-10-08, 시뮬레이터 학습 AE의 라벨 기간 문맥 누수 방지용)."""
    from src.simulator.streams import ours
    from src.world import v4
    df = ours()
    g = df[(df["product"] == prod) & (df["ts"] < "2020-10-21")]
    if before is not None:
        g = g[g.groupby("session")["ts"].transform("max") < before]
    res = v4.stream_res()[f"OURS / {prod}"]
    out = []
    zc = [f"z_{c}" for c in FEATS]
    for _, s in g.groupby("session"):
        if len(s) >= 40:
            z = s[zc].to_numpy(np.float32)[:CTX]
            out.append({"z": np.nan_to_num(z), "m": ~np.isnan(z), "gap": np.log1p(np.nan_to_num(s["gap_s"].to_numpy(np.float32)[:CTX], nan=0).clip(0, 1800)) / 7, "r": res})
    return out


@torch.no_grad()
def gen_sessions(v9, model, ctxs, lens, rng):
    """세션들을 한꺼번에 생성 (배치). 반환: 세션별 z (길이 = lens[i])."""
    from src.world import v5, v7
    B, Lmax = len(lens), max(lens)
    picks = [ctxs[i] for i in rng.choice(len(ctxs), B)]
    xs, cs, ss, ms, Zs = [], [], [], [], []
    for p in picks:
        st = np.zeros((CTX, 1), np.float32); st[0] = 1
        x, zn, rn, (c, s) = v9.build(p["z"], p["m"], p["gap"][:, None], st, p["r"])
        xs.append(x); cs.append(c); ss.append(s); ms.append(p["m"][-1]); Zs.append(zn)
    gen = torch.Generator(); gen.manual_seed(int(rng.integers(1 << 31)))
    out, h = model(torch.tensor(np.stack(xs)))
    msk = torch.tensor(np.stack(ms).astype(np.float32))
    ctx = torch.tensor(np.stack(xs)[:, 0, 3 * 24 + 2:])
    gap = torch.tensor([[float(np.median(p["gap"][1:])), 0.0] for p in picks], dtype=torch.float32)
    hist = [torch.tensor(np.stack([z[t] for z in Zs])) for t in range(CTX)]
    zp = v7.sample(out, hist[-1], msk, gen)
    for _ in range(Lmax):
        hist.append(zp)
        a = torch.stack(hist[-v5.ANCH:], 1).median(1).values
        inp = torch.cat([zp, 1 - msk, gap, a, ctx], -1)[:, None]
        out, h = model(inp, h)
        zp = v7.sample(out, zp, msk, gen)
    Zn = torch.stack(hist[CTX:CTX + Lmax], 1).numpy()                 # (B, Lmax, D)
    res = []
    for i, p in enumerate(picks):
        z = Zn[i, :lens[i]]
        const = (np.abs(np.diff(p["z"], axis=0)) < p["r"] / 2).all(0)
        zc_last = (p["z"][-1] - cs[i]) / ss[i]
        z[:, const] = zc_last[const]
        res.append(np.where(ms[i], z * ss[i] + cs[i], 0))
    return res


def make_day(prod, theta, rng, v9, model, ctxs, stats, v0=None):
    from src.simulator.streams import to_raw
    pr = load_profile(OUT_DIR / "simulator" / f"profile_{prod}.npz")
    th = {k: v for k, v in theta.items() if k not in ("set", "pm_interval")}
    p = replace(T.Params(), profile=pr, order_rate=0.005, **th)
    d = T.generate_day(rng, p)
    if v0 is not None:
        d.v0 = v0
    lens = np.bincount(d.session).tolist()
    Z = np.concatenate(gen_sessions(v9, model, ctxs, lens, rng))
    X = to_raw(Z, stats, prod, quantize=True).to_numpy()
    # 설비 급변
    for c, v in T.A_SHIFT.items():
        X[d.a_event, FEATS.index(c)] += p.a_scale * v * rng.uniform(0.7, 1.3, d.a_event.sum())
    # 재료·수분형: 건조 이상 구간마다 계량 시간 +, 절환 압력 ±
    m = d.moist
    starts = np.where(m & ~np.r_[False, m[:-1]])[0]
    for s0 in starts:
        e = s0
        while e < len(m) and m[e]:
            e += 1
        ss = d.session[s0]
        ix = np.where(d.session == ss)[0]
        sd = lambda j: max(np.median(np.abs(X[ix, j] - np.median(X[ix, j]))) * 1.4826, stats[prod][2][j])
        k = rng.uniform(0.5, 1.5)
        X[s0:e, PT] += k * sd(PT)
        X[s0:e, SOP] += rng.choice([-1, 1]) * k * sd(SOP)
    d.X = X
    return d


def main(n_days=N_DAYS, names=None, tag=""):
    """가상 하루 n_days일(제품별)에서 모델 names(기본: 등록 모델 전부)의 유형별 검출·정책·ARL0. tag는 결과 파일 접두어."""
    from src.simulator.streams import ours, z_stats
    v9, model = world()
    stats = z_stats(ours())
    H = pd.read_csv(OUT_DIR / "simulator" / "v5" / "hm_accepted.csv")       # history matching v5 통과 세트
    extra = [c for c in ("pm_interval", "lot_sd", "ep_len_max", "ep_len_min", "moist_len", "k_share") if c in H.columns]
    ens = H[["set"] + list(PRIORS) + extra].to_dict("records")
    pre = "wm_v5_"
    pre = pre + (tag + "_" if tag else "")
    names = names or list(det.REGISTRY)
    mrows, prows, arl = [], [], []
    for prod in ("CN7", "RG3"):
        dets = {n: det.load(n, prod) for n in names}                   # 모델 수와 무관하게 가상 하루의 난수 흐름은 같음 (공통 난수)
        ctxs = contexts(prod)
        rng = np.random.default_rng(SEED + (0 if prod == "CN7" else 1))
        print(f"{prod}: 문맥 세션 {len(ctxs)}개", flush=True)
        V = since_pm = None
        for k in range(n_days):
            th = ens[rng.integers(len(ens))]
            if k % 10 == 0 or V is None:                                # 벤트 막힘을 날짜 사이에 이어 감, 10일마다 세트 교체 (정상상태에서 새로 시작)
                th_run = th; V, since_pm = rng.uniform(0, th["vent_rate"] * th["pm_interval"]), rng.uniform(0, th["pm_interval"])
            th = th_run
            if since_pm >= th["pm_interval"]:
                V, since_pm = 0.0, 0
            d = make_day(prod, th, rng, v9, model, ctxs, stats, V)
            V += th["vent_rate"] * len(d.X); since_pm += len(d.X)
            Xdf = pd.DataFrame(d.X, columns=FEATS)
            truth = run_day(d, {})["_defect"]
            good = ~truth.any(1) & (d.pos >= 20)
            for n, mdl in dets.items():
                sc = np.nan_to_num(mdl.score(Xdf, d.session), nan=0.0)
                w = sc > mdl.thr
                w3 = w | np.r_[False, w[:-1]] | np.r_[False, False, w[:-2]]
                r = {"product": prod, "model": n, "day": k, "good_shots": int(good.sum()), "good_warn": int(w[good].sum())}
                for j, t in enumerate(TYPES):
                    r[f"n_{t}"], r[f"hit_{t}"] = int(truth[:, j].sum()), int((truth[:, j] & w3).sum())
                mrows.append(r)
                arl.append({"product": prod, "model": n, "good_shots": int(good.sum()), "false_warn": int(w[good].sum())})
                res = {name: run_pol(d, sc, mdl.thr, pol, k) for name, pol in POL.items()}
                for tag, ref in (("P0 무작위(P3와 같은 검사량)", "P3 P2+습도가중 무작위1%"), ("P0' 무작위(P4와 같은 검사량)", "P4 P3+추가 센서")):
                    res[tag] = run_pol(d, np.zeros(len(d.X)), np.inf, {"r_rand": res[ref]["inspected"] / len(d.X)}, k)
                for name, o in res.items():
                    prows.append({"product": prod, "model": n, "day": k, "set": th.get("set", -1), "policy": name, "shots": o["shots"], "inspected": o["inspected"],
                                  "defects": o["defects"], **{f"n_{t}": o[f"n_{t}"] for t in TYPES}, **{f"found_{t}": o[f"found_{t}"] for t in TYPES}})
            if (k + 1) % 10 == 0:
                print(f"  {prod} {k + 1}/{n_days}일", flush=True)
    pd.set_option("display.width", 250)
    m = pd.DataFrame(mrows)
    g = m.groupby(["product", "model"]).sum(numeric_only=True)
    t = pd.DataFrame({"양품 경고 %": 100 * g["good_warn"] / g["good_shots"]})
    for x in TYPES:
        t[f"{TYPE_KO[x]} %"] = 100 * g[f"hit_{x}"] / g[f"n_{x}"].replace(0, np.nan)
    t.reset_index().to_csv(OUT / f"{pre}models.csv", index=False)
    print("[E1 월드 모델 시험장: 유형별 '그 샷~다음 2샷 안 경고' 비율]"); print(t.round(2).to_string())
    P = pd.DataFrame(prows)
    P["found"] = P[[f"found_{x}" for x in TYPES]].sum(1)
    rng = np.random.default_rng(SEED)
    rows = []
    for (prod, mdl), g2 in P.groupby(["product", "model"]):
        pv = g2.pivot_table(index="day", columns="policy", values=["found", "defects"], aggfunc="sum")
        dd = pv[("defects", "P0 무작위(P3와 같은 검사량)")].to_numpy()
        for a, b in (("P3 P2+습도가중 무작위1%", "P0 무작위(P3와 같은 검사량)"), ("P4 P3+추가 센서", "P0' 무작위(P4와 같은 검사량)")):
            diff = (pv[("found", a)] - pv[("found", b)]).to_numpy()
            bs = [diff[i].sum() / dd[i].sum() for i in (rng.integers(len(dd), size=len(dd)) for _ in range(1000))]
            rows.append({"product": prod, "model": mdl, "비교": f"{a.split()[0]} − 같은 검사량 무작위", "검출 차이 %p": 100 * diff.sum() / dd.sum(),
                         "5%": 100 * np.percentile(bs, 5), "95%": 100 * np.percentile(bs, 95)})
    gt = pd.DataFrame(rows)
    # 세트 간 불확실성 (2026-10-07 추가): 하루 부트스트랩은 같은 앙상블 안 표본 잡음만 반영. 메커니즘 크기 불확실성은
    #   (a) 2일 이상 뽑힌 세트별 이득의 양수 비율 (b) 세트 단위 군집 부트스트랩 90% (세트를 다시 뽑고 그 세트의 날을 모두 포함)
    P.to_csv(OUT / f"{pre}policy_days.csv.gz", index=False)
    srows = []
    for (prod, mdl), g2 in P.groupby(["product", "model"]):
        pv = g2.pivot_table(index=["set", "day"], columns="policy", values=["found", "defects"], aggfunc="sum")
        for a, b in (("P3 P2+습도가중 무작위1%", "P0 무작위(P3와 같은 검사량)"), ("P4 P3+추가 센서", "P0' 무작위(P4와 같은 검사량)")):
            d = pd.DataFrame({"diff": pv[("found", a)] - pv[("found", b)], "dd": pv[("defects", b)]}).groupby(level="set").agg(["sum", "size"])
            ok = d[("diff", "size")] >= 2
            per = d.loc[ok, ("diff", "sum")] / d.loc[ok, ("dd", "sum")].replace(0, np.nan)
            sets = d.index.to_numpy()
            bs = []
            for _ in range(1000):
                pick = rng.choice(sets, len(sets))
                bs.append(d.loc[pick, ("diff", "sum")].sum() / d.loc[pick, ("dd", "sum")].sum())
            srows.append({"product": prod, "model": mdl, "비교": f"{a.split()[0]} − 같은 검사량 무작위", "세트 수": int(ok.sum()),
                          "이득>0 세트 비율": float((per > 0).mean()), "세트별 이득 중앙값 %p": 100 * float(per.median()),
                          "세트 부트스트랩 5%": 100 * np.percentile(bs, 5), "세트 부트스트랩 95%": 100 * np.percentile(bs, 95)})
    gt = gt.merge(pd.DataFrame(srows), on=["product", "model", "비교"])
    gt.to_csv(OUT / f"{pre}gain.csv", index=False)
    print("[E2 같은 검사량 무작위 대비]"); print(gt.round(2).to_string(index=False))
    gp = P.groupby(["product", "model", "policy"]).sum(numeric_only=True)
    tp = pd.DataFrame({"검사량 %": 100 * gp["inspected"] / gp["shots"], "검출 %": 100 * gp["found"] / gp["defects"]}).reset_index()
    tp.to_csv(OUT / f"{pre}policies.csv", index=False)
    A = pd.DataFrame(arl).groupby(["product", "model"]).sum()
    A["ARL0"] = A["good_shots"] / A["false_warn"].replace(0, np.nan)
    A.reset_index().to_csv(OUT / f"{pre}arl.csv", index=False)
    print("[E4 ARL0]"); print(A.round(1).to_string())




def export_days(n=3):
    """대시보드용: 제품마다 월드 모델 시험장 가상 하루 n개 (공정값 일부, 숨은 상태, 불량, 모델 경고)."""
    from src.simulator.streams import ours, z_stats
    v9, model = world()
    stats = z_stats(ours())
    H = pd.read_csv(OUT_DIR / "simulator" / "v5" / "hm_accepted.csv")             # 최종 구성 (history matching v5)
    extra = [c for c in ("pm_interval", "lot_sd", "ep_len_max", "ep_len_min", "moist_len", "k_share") if c in H.columns]
    ens = H[["set"] + list(PRIORS) + extra].to_dict("records")
    rows = []
    for prod in ("CN7", "RG3"):
        dets = {n_: det.load(n_, prod) for n_ in det.REGISTRY}
        ctxs = contexts(prod)
        rng = np.random.default_rng(SEED + 99)
        for k in range(n):
            th = ens[rng.integers(len(ens))]
            d = make_day(prod, th, rng, v9, model, ctxs, stats, rng.uniform(0, th["vent_rate"] * th["pm_interval"]))
            Xdf = pd.DataFrame(d.X, columns=FEATS)
            truth = run_day(d, {})["_defect"]
            typ = np.array([""] * len(d.X), dtype=object)
            for j, t in enumerate(TYPES):
                typ[truth[:, j] & (typ == "")] = TYPE_KO[t]
            r = pd.DataFrame({"product": prod, "day": k, "shot": np.arange(len(d.X)), "session": d.session,
                              "Max_Injection_Speed": Xdf["Max_Injection_Speed"], "Plasticizing_Time": Xdf["Plasticizing_Time"],
                              "Max_Injection_Pressure": Xdf["Max_Injection_Pressure"], "defect": typ, "moist": d.moist, "order": d.order,
                              "vent": d.v0 + d.p.vent_rate * np.arange(len(d.X))})
            for n_, mdl in dets.items():
                r[f"score_{n_}"] = np.nan_to_num(mdl.score(Xdf, d.session), nan=0.0)
                r[f"thr_{n_}"] = mdl.thr
            rows.append(r)
    pd.concat(rows).to_csv(OUT / "wm_days.csv.gz", index=False)
    print("저장:", OUT / "wm_days.csv.gz")




# ---------------------------------------------------------------- 조건 실험: 세션 중간 설정 변경 + 물리식 전파 (2026-10-08)
"""python -m src.simulator.testbed --conditions [--days=30]

목적: 작업자가 세션 중간에 설정(용융 온도·사출속도)을 바꾸는 정상 운영이 경보를 얼마나 내는지, 그리고
  시뮬레이터가 그 변경을 물리적으로 일관되게 만들 때(물리식 전파)와 설정 변수만 옮길 때 결과가 어떻게 다른지 본다.
설정 (결과 보기 전 고정)
  하루      : 최종 구성(make_day, history matching v5 세트 하루마다 하나, 벤트 초기값 정상상태 무작위). 제품당 30일. 조건끼리 같은 난수
  변경      : 160샷 이상 세션의 100번째 샷부터 세션 끝까지 +1SD (제품 프로필 세션 간 SD: 배럴 1 온도, 최대 사출속도)
  조건      : 기준(변경 없음) / 온도+물리 / 온도만 / 속도+물리 / 속도만
              물리 = bench.physics.PhysicsModel(그 제품 탐지 학습 30일로 적합) 계수로 충전·사출 시간, 사출·절환 압력, 가소화 시간을 함께 이동
              만 = 설정 변수(배럴 1~3 온도 또는 사출속도)만 이동 (이전 시뮬레이터 방식: 다른 변수는 반응하지 않음)
              불량 위험: 변경 이후 샷의 가스 로짓에 twin과 같은 계수(온도 0.6, 속도 0.4 × 1SD)를 더함 (두 방식 같음)
  지표      : 변경 후 30샷 안 양품 경고율(설정 변경 오경보), 변경 전 같은 세션 양품 경고율, 불량률(1,000샷당)
  모델      : final_deploy, speed_rule, physics_ad
결과: outputs/simulator/wm_v5_conditions.csv
"""
STEP_AT, STEP_MIN, STEP_WIN, GAS_BETA = 100, 160, 30, {"temp": 0.6, "speed": 0.4}


def apply_step(d, prod, kind, physics, pm, ssd):
    X = d.X.copy()
    step = np.zeros(len(X), bool)
    for s in np.unique(d.session):
        ix = np.where(d.session == s)[0]
        if len(ix) >= STEP_MIN:
            step[ix[STEP_AT:]] = True
    if kind is None or not step.any():
        return X, step
    dT = ssd[FEATS.index("Barrel_Temperature_1")] if kind == "temp" else 0.0
    j = FEATS.index("Max_Injection_Speed")
    dlv = np.log((np.median(X[:, j]) + ssd[j]) / np.median(X[:, j])) if kind == "speed" else 0.0
    if physics:
        X[step] = pm.propagate(X[step], d_temp_melt=dT, d_log_speed=dlv)
    else:
        for c in ("Barrel_Temperature_1", "Barrel_Temperature_2", "Barrel_Temperature_3"):
            X[step, FEATS.index(c)] += dT
        X[step, j] *= np.exp(dlv)
    d.gas_logit_level = d.gas_logit_level + GAS_BETA[kind] * step
    return X, step


def conditions(n_days=30):
    from src.simulator.physics import PhysicsModel
    from src.simulator.streams import ours, z_stats
    v9, model = world()
    stats = z_stats(ours())
    H = pd.read_csv(OUT_DIR / "simulator" / "v5" / "hm_accepted.csv")
    extra = [c for c in ("pm_interval", "lot_sd", "ep_len_max", "ep_len_min", "moist_len", "k_share") if c in H.columns]
    ens = H[["set"] + list(PRIORS) + extra].to_dict("records")
    names = ["final_deploy", "speed_rule", "physics_ad"]
    conds = {"기준": (None, False), "온도+1SD 물리 전파": ("temp", True), "온도+1SD 설정만": ("temp", False),
             "속도+1SD 물리 전파": ("speed", True), "속도+1SD 설정만": ("speed", False)}
    rows = []
    for prod in ("CN7", "RG3"):
        dets = {n: det.load(n, prod) for n in names}
        pm = PhysicsModel().fit(det.train_window(prod).iloc[:int(len(det.train_window(prod)) * (1 - det.VAL_FRAC))])
        ssd = load_profile(OUT_DIR / "simulator" / f"profile_{prod}.npz")["session_sd"]
        ctxs = contexts(prod)
        for cname, (kind, phys) in conds.items():
            rng = np.random.default_rng(SEED + 40 + (0 if prod == "CN7" else 1))   # 조건끼리 같은 하루
            for k in range(n_days):
                th = ens[rng.integers(len(ens))]
                d = make_day(prod, th, rng, v9, model, ctxs, stats, rng.uniform(0, th["vent_rate"] * th["pm_interval"]))
                d.X, step = apply_step(d, prod, kind, phys, pm, ssd)
                truth = run_day(d, {})["_defect"]
                good = ~truth.any(1) & (d.pos >= 20)
                first = step & ~np.r_[False, step[:-1]]
                after = np.zeros(len(step), bool)
                for i in np.where(first)[0]:
                    after[i:i + STEP_WIN] = True
                after &= step
                before = np.zeros(len(step), bool)
                for i in np.where(first)[0]:
                    before[max(0, i - STEP_WIN):i] = True
                Xdf = pd.DataFrame(d.X, columns=FEATS)
                for n, mdl in dets.items():
                    w = np.nan_to_num(mdl.score(Xdf, d.session), nan=0.0) > mdl.thr
                    rows.append({"product": prod, "condition": cname, "model": n, "day": k, "shots": len(d.X), "defects": int(truth.any(1).sum()),
                                 "after_good": int((after & good).sum()), "after_warn": int((w & after & good).sum()),
                                 "before_good": int((before & good).sum()), "before_warn": int((w & before & good).sum()),
                                 "good": int(good.sum()), "good_warn": int((w & good).sum())})
            print(f"  {prod} {cname} 완료", flush=True)
    c = pd.DataFrame(rows)
    g = c.groupby(["product", "condition", "model"], sort=False).sum(numeric_only=True)
    t = pd.DataFrame({"불량/1000샷": 1000 * g["defects"] / g["shots"],
                      "변경 전 30샷 경고 %": 100 * g["before_warn"] / g["before_good"].replace(0, np.nan),
                      "변경 후 30샷 경고 %": 100 * g["after_warn"] / g["after_good"].replace(0, np.nan),
                      "전체 양품 경고 %": 100 * g["good_warn"] / g["good"], "변경 수(샷)": g["after_good"]}).reset_index()
    t.to_csv(OUT / "wm_v5_conditions.csv", index=False)
    pd.set_option("display.width", 250)
    print("[조건 실험: 세션 중간 설정 변경]"); print(t.round(2).to_string(index=False))


if __name__ == "__main__":
    arg = lambda k, d: next((a.split("=")[1] for a in sys.argv if a.startswith(f"--{k}=")), d)
    if "--conditions" in sys.argv:
        conditions(int(arg("days", 30)))
    elif "--export" in sys.argv:
        export_days()
    else:
        m = arg("models", None)
        main(int(arg("days", N_DAYS)), m.split(",") if m else None, arg("tag", ""))
