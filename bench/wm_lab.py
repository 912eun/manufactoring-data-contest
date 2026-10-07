"""학습형 월드 모델 기반 시험장: 정상 공정 흐름 = 월드 모델 v10, 불량 = 메커니즘 + 데이터 기반 신호. python -m bench.wm_lab [--days=N]

구성 (2026-10-07, 결과 보기 전 고정)
  정상 공정값 : world.v10 (iter 2000; 같은 공장 다른 설비로 학습, 처음 보는 설비 보류 흐름에서 현실성 기준 통과). 미세조정 없음
                세션마다 CN7·RG3 대회 제공 기간(~10/20) 실측 세션의 앞 32샷을 문맥으로 주고 그 세션 길이만큼 생성
                z → 원값: bench.sim.z_stats, 기록 해상도 반올림, 설정값 유지 규칙(HOLD_CONST)
  세션 구조·숨은 상태·불량 확률: twin.sim.generate_day (제품 프로필 세션 길이, 생산지시 교체 0.005/샷, 습도)
                + history matching 앙상블 117세트 중 하루마다 하나 (bench.lab_ensemble과 같음). twin이 만든 공정값 X는 버리고 월드 모델 값으로 교체
  불량 신호 (공정값에 더함)
    설비 급변(A형)   : 10/16 실측 변화량 A_SHIFT × U(0.7, 1.3) (twin과 같음)
    재료·수분형      : 건조 이상 구간(교체 시 포함) 동안 계량 시간 + k·s, 절환 압력 ± k·s (s = 그 세션 생성값의 robust SD, k ~ U(0.5, 1.5) 구간마다)
                       근거: RG3 미성형 실측(계량 시간·위치 유의, 상한 이웃 양품 SD의 1.0~1.4배), Zenodo 17240390(재료 변화 → 계량 시간·절환 압력)
    벤트·가스 에피소드: 공정값 신호 없음 (문헌: 캐비티 가스 센서로만 감지, twin의 추가 센서 모델 사용)
  실험 (bench.lab_ensemble과 같은 정의): E1 유형별 검출, E2 정책 P0~P4 + 같은 검사량 무작위, E4 ARL0. 제품당 기본 60일
  --abc: 하루마다 history matching 400세트를 ABC 가중치(bench.abc_weights)로 추출 (2026-10-07 추가; 습도 효과를 실측 쪽으로).
          결과 파일 접두어 wm_abc_
  --v5: history matching v5 앙상블 (벤트 v2 + 로트 성향 + 에피소드·수분 구간 길이 + 공통 원인). 접두어 wm_v5_
  --v2: 벤트 v2 앙상블(outputs/twin/v2/hm_accepted.csv), 벤트 막힘을 날짜 사이에 이어 가고 정비 주기(pm_interval)마다 초기화. 접두어 wm_v2_
  비교: 같은 하루 구조에서 twin 공정값(실측 잔차 프로필) 기반 결과와 나란히 (bench.lab_ensemble 결과)
결과: outputs/bench/wm_{models,policies,gain,arl}.csv
"""
import sys
from dataclasses import replace

import numpy as np
import pandas as pd
import torch

from src.config import FEATS, OUT_DIR, SEED
from twin import sim as T
from twin.policy import run_day
from twin.priors import PRIORS
from twin.profile import load as load_profile
from . import detectors as det
from .lab import POL, TYPES, TYPE_KO, run_pol

OUT = OUT_DIR / "bench"

N_DAYS = 60
CTX = 32
PT, SOP = FEATS.index("Plasticizing_Time"), FEATS.index("Max_Switch_Over_Pressure")


def world():
    import world.v10  # noqa: F401  (v9 모듈을 v10 설정으로)
    from world import v9
    v9.HOLD_CONST = True
    return v9, v9.load9(2000)


def contexts(prod):
    """CN7·RG3 대회 제공 기간 세션(≥ 40샷)의 앞 32샷 (z), 해상도 r."""
    from bench.sim import ours
    from world import v4
    df = ours()
    g = df[(df["product"] == prod) & (df["ts"] < "2020-10-21")]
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
    from world import v5, v7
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
    from bench.sim import to_raw
    pr = load_profile(OUT_DIR / "twin" / f"profile_{prod}.npz")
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


def main():
    from bench.sim import ours, z_stats
    n_days = int(next((a.split("=")[1] for a in sys.argv if a.startswith("--days=")), N_DAYS))
    v9, model = world()
    stats = z_stats(ours())
    abc, v2 = "--abc" in sys.argv, ("--v2" in sys.argv or "--v5" in sys.argv)
    hmv = "v5" if "--v5" in sys.argv else "v2"                         # --v5: 로트 성향·가스 시간 구조·공통 원인 (history matching v5)
    if v2:
        H = pd.read_csv(OUT_DIR / "twin" / hmv / "hm_accepted.csv")
        extra = [c for c in ("pm_interval", "lot_sd", "ep_len_max", "ep_len_min", "moist_len", "k_share") if c in H.columns]
        ens, wts = H[["set"] + list(PRIORS) + extra].to_dict("records"), None
    elif abc:
        H = pd.read_csv(OUT_DIR / "twin" / "hm_weighted.csv")
        ens, wts = H[["set"] + list(PRIORS)].to_dict("records"), H["w"].to_numpy()
    else:
        ens = pd.read_csv(OUT_DIR / "twin" / "hm_accepted.csv")[["set"] + list(PRIORS)].to_dict("records")
        wts = None
    pre = ("wm_v5_" if hmv == "v5" else "wm_v2_") if v2 else ("wm_abc_" if abc else "wm_")
    mrows, prows, arl = [], [], []
    for prod in ("CN7", "RG3"):
        dets = {n: det.load(n, prod) for n in det.REGISTRY}
        ctxs = contexts(prod)
        rng = np.random.default_rng(SEED + (0 if prod == "CN7" else 1))
        print(f"{prod}: 문맥 세션 {len(ctxs)}개", flush=True)
        V = since_pm = None
        for k in range(n_days):
            th = ens[rng.choice(len(ens), p=wts)] if wts is not None else ens[rng.integers(len(ens))]
            v0 = None
            if v2:                                                      # 벤트 막힘을 날짜 사이에 이어 감 (세트가 바뀌면 정상상태에서 새로 시작)
                if k % 10 == 0 or V is None:
                    th_run = th; V, since_pm = rng.uniform(0, th["vent_rate"] * th["pm_interval"]), rng.uniform(0, th["pm_interval"])
                th = th_run
                if since_pm >= th["pm_interval"]:
                    V, since_pm = 0.0, 0
                v0 = V
            d = make_day(prod, th, rng, v9, model, ctxs, stats, v0)
            if v2:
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


if __name__ == "__main__" and "--export" not in sys.argv:
    main()


def export_days(n=3):
    """대시보드용: 제품마다 월드 모델 시험장 가상 하루 n개 (공정값 일부, 숨은 상태, 불량, 모델 경고)."""
    from bench.sim import ours, z_stats
    v9, model = world()
    stats = z_stats(ours())
    H = pd.read_csv(OUT_DIR / "twin" / "v5" / "hm_accepted.csv")             # 최종 구성 (history matching v5)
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


if __name__ == "__main__" and "--export" in sys.argv:
    export_days()
