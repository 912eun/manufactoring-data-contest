"""history matching 앙상블 위 실험: 모델 적용 · 검사 정책 · 고장 강도 · 런 길이. python -m bench.lab_ensemble [--models=...]

설정 (2026-10-07, 결과 보기 전 고정)
  앙상블  : bench.history_match wave 2의 타당한 세트(outputs/twin/hm_accepted.csv). 가상 하루마다 세트 하나를 무작위로 뽑음
            (기존 bench.lab의 임의 무작위화 범위 RAND_TRAIN을 대체). 제품 프로필 + 생산지시 교체 0.005/샷
  E1 모델 : 제품당 150일. 불량 유형별 '그 샷~다음 2샷 안 경고' 비율, 양품 경고율
  E2 정책 : bench.lab과 같은 P1~P4, 같은 검사량 무작위 P0·P0'. 하루 부트스트랩 5~95%
            + 세트 간 불확실성: 세트별 평균 이득의 분포 (세트당 2일 이상인 세트만)
  E3 강도 : Tennessee Eastman식 고장 강도 단계 (Reinartz et al. 2021). 설비 급변 변화량 ×0.25/0.5/1/2, 강도마다 제품당 60일
            → 급변 사건(연속 급변 샷 묶음)의 2샷 안 검출률과 검출 지연(샷)
  E4 런 길이: SPC 평균 런 길이(ARL) 관행. ARL0 = 양품 샷 사이 오경보 간격의 평균 (E1 하루들에서), ARL1 = E3의 검출 지연
수정 (1차 실행 후): 생산지시 교체 시 설정 계단 0.5 SD(가정) → 0.03 SD(실측, twin/sim.py). 1차에서 speed_rule ARL0가 16샷으로
  실측(경고 0.1~2%)과 맞지 않았고 고장 강도 검출률이 강도와 무관하게 출렁임. 1차 결과는 outputs/bench/ens_v1/
결과: outputs/bench/ens_{models,policies,gain,intensity,arl}.csv
"""
import sys
from dataclasses import replace

import numpy as np
import pandas as pd

from src.config import OUT_DIR, SEED
from twin import sim as T
from twin.policy import run_day
from twin.profile import load as load_profile
from twin.priors import PRIORS
from . import detectors as det
from .lab import POL, TYPES, TYPE_KO, detector_scores, run_pol
from .run import OUT

N_DAYS, N_INT, ORDER_RATE = 150, 60, 0.005
SCALES = (0.25, 0.5, 1.0, 2.0)


def ensemble():
    acc = pd.read_csv(OUT_DIR / "twin" / "hm_accepted.csv")
    return acc[["set"] + list(PRIORS)].to_dict("records")


def day_params(prod, theta, **over):
    pr = load_profile(OUT_DIR / "twin" / f"profile_{prod}.npz")
    th = {k: v for k, v in theta.items() if k != "set"}
    th.update(over)
    return replace(T.Params(), profile=pr, order_rate=ORDER_RATE, **th)


def a_events(d):
    """연속 급변 샷 묶음의 시작 위치."""
    a = d.a_event
    return np.where(a & ~np.r_[False, a[:-1]])[0]


def main():
    arg = next((a.split("=")[1] for a in sys.argv if a.startswith("--models=")), None)
    models = arg.split(",") if arg else list(det.REGISTRY)
    ens = ensemble()
    print(f"앙상블 세트 {len(ens)}개", flush=True)
    mrows, prows, irows, arl = [], [], [], []
    for prod in ("CN7", "RG3"):
        dets = {n: det.load(n, prod) for n in models}
        rng = np.random.default_rng(SEED + (0 if prod == "CN7" else 1))
        for k in range(N_DAYS):
            th = ens[rng.integers(len(ens))]
            d = T.generate_day(rng, day_params(prod, th))
            sc = detector_scores(d, dets)
            truth = run_day(d, {})["_defect"]
            good = ~truth.any(1) & (d.pos >= 20)
            for n, m in dets.items():
                w = sc[n] > m.thr
                w3 = w | np.r_[False, w[:-1]] | np.r_[False, False, w[:-2]]
                r = {"product": prod, "model": n, "day": k, "set": th["set"], "good_shots": int(good.sum()), "good_warn": int(w[good].sum())}
                for j, t in enumerate(TYPES):
                    r[f"n_{t}"], r[f"hit_{t}"] = int(truth[:, j].sum()), int((truth[:, j] & w3).sum())
                mrows.append(r)
                fw = np.where(w & good)[0]
                arl.append({"product": prod, "model": n, "good_shots": int(good.sum()), "false_warn": len(fw)})
                res = {name: run_pol(d, sc[n], m.thr, pol, k) for name, pol in POL.items()}
                for tag, ref in (("P0 무작위(P3와 같은 검사량)", "P3 P2+습도가중 무작위1%"), ("P0' 무작위(P4와 같은 검사량)", "P4 P3+추가 센서")):
                    res[tag] = run_pol(d, np.zeros(len(d.X)), np.inf, {"r_rand": res[ref]["inspected"] / len(d.X)}, k)
                for name, o in res.items():
                    prows.append({"product": prod, "model": n, "day": k, "set": th["set"], "policy": name, "shots": o["shots"],
                                  "inspected": o["inspected"], "defects": o["defects"],
                                  **{f"n_{t}": o[f"n_{t}"] for t in TYPES}, **{f"found_{t}": o[f"found_{t}"] for t in TYPES}})
        for sc_ in SCALES:
            rng = np.random.default_rng(SEED + 50 + int(sc_ * 100))
            for k in range(N_INT):
                th = ens[rng.integers(len(ens))]
                d = T.generate_day(rng, day_params(prod, th, a_scale=sc_, a_rate=max(th["a_rate"], 1 / 1500)))
                sc = detector_scores(d, dets)
                for n, m in dets.items():
                    w = sc[n] > m.thr
                    for s0 in a_events(d):
                        hit = np.where(w[s0:s0 + 6])[0]
                        irows.append({"product": prod, "model": n, "scale": sc_, "lag": int(hit[0]) if len(hit) else 99})
        print(f"  {prod} 완료", flush=True)

    pd.set_option("display.width", 250)
    m = pd.DataFrame(mrows)
    g = m.groupby(["product", "model"]).sum(numeric_only=True)
    t = pd.DataFrame({"양품 경고 %": 100 * g["good_warn"] / g["good_shots"]})
    for x in TYPES:
        t[f"{TYPE_KO[x]} %"] = 100 * g[f"hit_{x}"] / g[f"n_{x}"].replace(0, np.nan)
    t.reset_index().to_csv(OUT / "ens_models.csv", index=False)
    print("[E1 모델 적용] 유형별 '그 샷~다음 2샷 안 경고' 비율 (앙상블)"); print(t.round(2).to_string())

    P = pd.DataFrame(prows)
    g = P.groupby(["product", "model", "policy"]).sum(numeric_only=True)
    t = pd.DataFrame({"검사량 %": 100 * g["inspected"] / g["shots"], "검출 %": 100 * g[[f"found_{x}" for x in TYPES]].sum(1) / g["defects"]})
    for x in TYPES:
        t[TYPE_KO[x]] = 100 * g[f"found_{x}"] / g[f"n_{x}"].replace(0, np.nan)
    t.reset_index().to_csv(OUT / "ens_policies.csv", index=False)
    print("[E2 정책]"); print(t.round(1).to_string())
    P["found"] = P[[f"found_{x}" for x in TYPES]].sum(1)
    rng = np.random.default_rng(SEED)
    rows = []
    for (prod, mdl), g2 in P.groupby(["product", "model"]):
        pv = g2.pivot_table(index=["day", "set"], columns="policy", values=["found", "defects"], aggfunc="sum").reset_index()
        dd = pv[("defects", "P0 무작위(P3와 같은 검사량)")].to_numpy()
        for a, b in (("P3 P2+습도가중 무작위1%", "P0 무작위(P3와 같은 검사량)"), ("P4 P3+추가 센서", "P0' 무작위(P4와 같은 검사량)")):
            diff = (pv[("found", a)] - pv[("found", b)]).to_numpy()
            bs = [diff[i].sum() / dd[i].sum() for i in (rng.integers(len(dd), size=len(dd)) for _ in range(1000))]
            per_set = pd.DataFrame({"set": pv["set"], "diff": diff, "dd": dd}).groupby("set").sum()
            per_set = per_set[per_set["dd"] > 0]
            ps = 100 * per_set["diff"] / per_set["dd"]
            rows.append({"product": prod, "model": mdl, "비교": f"{a.split()[0]} − 같은 검사량 무작위", "검출 차이 %p": 100 * diff.sum() / dd.sum(),
                         "하루 부트스트랩 5%": 100 * np.percentile(bs, 5), "95%": 100 * np.percentile(bs, 95),
                         "세트별 이득 > 0 비율": float((ps > 0).mean()), "세트 수": len(ps)})
    gt = pd.DataFrame(rows)
    gt.to_csv(OUT / "ens_gain.csv", index=False)
    print("[E2 같은 검사량 무작위 대비]"); print(gt.round(2).to_string(index=False))

    I = pd.DataFrame(irows)
    it = I.groupby(["product", "model", "scale"]).agg(events=("lag", "size"), within2=("lag", lambda x: (x <= 2).mean()),
                                                       delay=("lag", lambda x: x[x < 99].mean())).reset_index()
    it.to_csv(OUT / "ens_intensity.csv", index=False)
    print("[E3 고장 강도] 급변 사건 2샷 안 검출률, 검출 지연(샷, 검출된 사건)"); print(it.round(3).to_string(index=False))

    A = pd.DataFrame(arl).groupby(["product", "model"]).sum()
    A["ARL0 (양품 샷/오경보)"] = A["good_shots"] / A["false_warn"].replace(0, np.nan)
    A = A.reset_index()
    A.to_csv(OUT / "ens_arl.csv", index=False)
    print("[E4 런 길이] ARL0"); print(A.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
