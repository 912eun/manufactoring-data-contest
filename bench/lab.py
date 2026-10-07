"""실험 환경(twin) 실험: 모델 적용 · 검사 정책 · 불량 조건. python -m bench.lab [models|policies|conditions|all] [--models=...]

twin = 데이터·배경지식 기반 가상 사출기 (twin/sim.py + 제품 프로필 twin/profile.py). 불량이 드물어 실측으로는 못 하는
비교를 같은 가상 하루들(공통 난수) 위에서 한다. 현실성: bench.twin_gate (흔들림·급변은 실측과 맞고, 경고율은 기간 차이가 커서
절대값은 실측 E1로 보고, 여기서는 상대 비교만 한다).

설정 (2026-10-07, 결과 보기 전 고정)
  하루     : 1,300샷. 제품 프로필(CN7·RG3) + 생산지시 교체 샷당 0.005(실측 1,000샷당 4.3~6.4회) + 습도 배율 1.30/SD(로트 분석)
             + 공정 가정 무작위화(twin.sim.RAND_TRAIN: 벤트 막힘 속도·수분·급변 빈도·에피소드·초기 불량). 제품당 150일
  모델     : bench.detectors REGISTRY (실제 그 제품 학습 30일로 학습, 임계도 실측 학습 구간에서 정함). 가상 공정값에 그대로 적용
  X1 모델  : 불량 유형별로 '그 샷 또는 다음 2샷 안 경고' 비율, 양품 샷 경고율 (정책 없이 모델만)
  X2 정책  : P1 경고 + 앞뒤 10샷 / P2 P1 + 교체·기동 후 30샷 / P3 P2 + 습도 가중 무작위 1% / P4 P3 + 추가 센서 경보 검사
             (벤트 가스 압력 > 1.1 또는 캐비티 압력 < −0.5) / P0 무작위 = P3와 같은 검사량. 청소·건조 점검 없음
  X3 조건  : 기준 대비 하나씩: 습도 +2SD, 생산지시 교체 ×3, 사출속도 설정 +1SD, 용융온도 +1SD, 벤트 막힘 속도 ×2, 설비 급변 ×3.
             불량률(1,000샷당, 유형별)과 P2 정책 검출 비율 (모델별). 무작위화 없이 기본 가정, 제품당 100일
  수정 (1차 결과 후, 2026-10-07): 교체 시 초기형 위험을 냉간 기동과 같게 두었더니 초기형이 불량의 33%(실제 라벨 10% = 5/52)
             → 교체 시 초기형 위험 배율 0.1 (기준 시뮬레이션 초기형 비중 ≈ 10%가 되도록). 추가 센서 정책 P4는 검사량이 커서
             P4와 같은 검사량의 무작위(P0')를 추가
  주의: 불량 발생 규칙은 방향은 문헌·데이터, 크기는 가정이다. X3은 '가정의 결과'를 보여 주는 민감도 실험이다.
결과: outputs/bench/lab_{models,policies,conditions}.csv
"""
import sys
from dataclasses import replace

import numpy as np
import pandas as pd

from src.config import OUT_DIR, SEED
from twin import sim as T
from twin.policy import run_day
from twin.profile import load as load_profile
from . import detectors as det
from .run import OUT

N_DAYS, N_COND = 150, 100
ORDER_RATE, RH_RR, ORDER_STARTUP = 0.005, 1.30, 0.1
TYPES = T.DEFECT_TYPES
TYPE_KO = {"gas": "가스", "short_vent": "벤트 미성형", "short_machine": "설비 급변 미성형", "startup": "초기(기동·교체)", "sporadic": "산발"}
POL = {
    "P1 경고+앞뒤10": dict(retro_n=10),
    "P2 P1+교체·기동후30": dict(retro_n=10, startup_n=30),
    "P3 P2+습도가중 무작위1%": dict(retro_n=10, startup_n=30, r_rand=0.01, rand_rh=RH_RR),
    "P4 P3+추가 센서": dict(retro_n=10, startup_n=30, r_rand=0.01, rand_rh=RH_RR, sensor_insp=(1.1, -0.5)),
}
CONDITIONS = {"기준": {}, "습도 +2SD": dict(rh_z=2.0), "생산지시 교체 ×3": dict(order_rate=3 * ORDER_RATE),
              "사출속도 설정 +1SD": dict(speed_offset=1.0), "용융온도 +1SD": dict(temp_offset=1.0),
              "벤트 막힘 속도 ×2": dict(vent_rate=2 * T.Params().vent_rate), "설비 급변 ×3": dict(a_rate=3 * T.Params().a_rate)}


def base_params(prod):
    pr = load_profile(OUT_DIR / "twin" / f"profile_{prod}.npz")
    return replace(T.Params(), profile=pr, order_rate=ORDER_RATE, rh_rr=RH_RR, order_startup=ORDER_STARTUP)


def detector_scores(d, dets):
    X = pd.DataFrame(d.X, columns=T.FEATS)
    return {n: np.nan_to_num(m.score(X, d.session), nan=0.0) for n, m in dets.items()}


def days(prod, n, seed, randomize=True, **over):
    rng = np.random.default_rng(seed)
    base = replace(base_params(prod), **over)
    for _ in range(n):
        p = T.sample_params(rng, T.RAND_TRAIN, base) if randomize else base
        yield T.generate_day(rng, p)


def run_pol(d, score, thr, pol, seed):
    d.score = score
    return run_day(d, {"thr": thr, **pol}, np.random.default_rng(seed))


def models_and_policies(models, do_models=True, do_pol=True):
    mrows, prow = [], []
    for prod in ("CN7", "RG3"):
        dets = {n: det.load(n, prod) for n in models}
        for k, d in enumerate(days(prod, N_DAYS, SEED + (0 if prod == "CN7" else 1))):
            sc = detector_scores(d, dets)
            truth = run_day(d, {})["_defect"]           # 불량은 정책과 무관 (청소 없음) → 같은 하루의 참값
            for n, m in dets.items():
                w = sc[n] > m.thr
                w3 = w | np.r_[False, w[:-1]] | np.r_[False, False, w[:-2]]
                good = ~truth.any(1) & (d.pos >= 20)
                if do_models:
                    r = {"product": prod, "model": n, "day": k, "good_shots": int(good.sum()), "good_warn": int(w[good].sum())}
                    for j, t in enumerate(TYPES):
                        r[f"n_{t}"], r[f"hit_{t}"] = int(truth[:, j].sum()), int((truth[:, j] & w3).sum())
                    mrows.append(r)
                if do_pol:
                    res = {name: run_pol(d, sc[n], m.thr, pol, k) for name, pol in POL.items()}
                    vol = res["P3 P2+습도가중 무작위1%"]["inspected"] / len(d.X)
                    res["P0 무작위(P3와 같은 검사량)"] = run_pol(d, np.zeros(len(d.X)), np.inf, {"r_rand": vol}, k)
                    vol4 = res["P4 P3+추가 센서"]["inspected"] / len(d.X)
                    res["P0' 무작위(P4와 같은 검사량)"] = run_pol(d, np.zeros(len(d.X)), np.inf, {"r_rand": vol4}, k)
                    for name, o in res.items():
                        prow.append({"product": prod, "model": n, "day": k, "policy": name, "shots": o["shots"], "inspected": o["inspected"],
                                     "defects": o["defects"], **{f"n_{t}": o[f"n_{t}"] for t in TYPES}, **{f"found_{t}": o[f"found_{t}"] for t in TYPES}})
        print(f"  {prod} 완료", flush=True)
    pd.set_option("display.width", 250)
    if do_models:
        m = pd.DataFrame(mrows)
        g = m.groupby(["product", "model"]).sum(numeric_only=True)
        t = pd.DataFrame({"양품 경고 %": 100 * g["good_warn"] / g["good_shots"]})
        for x in TYPES:
            t[f"{TYPE_KO[x]} %"] = 100 * g[f"hit_{x}"] / g[f"n_{x}"].replace(0, np.nan)
            t[f"{TYPE_KO[x]} n"] = g[f"n_{x}"]
        t.reset_index().to_csv(OUT / "lab_models.csv", index=False)
        print("[X1 모델 적용] 불량 유형별 '그 샷~다음 2샷 안 경고' 비율"); print(t.round(2).to_string())
    if do_pol:
        pdf = pd.DataFrame(prow)
        pdf.to_csv(OUT / "lab_policies_raw.csv", index=False)
        g = pdf.groupby(["product", "model", "policy"]).sum(numeric_only=True)
        t = pd.DataFrame({"검사량 %": 100 * g["inspected"] / g["shots"],
                          "검출 %": 100 * g[[f"found_{x}" for x in TYPES]].sum(1) / g["defects"]})
        for x in TYPES:
            t[TYPE_KO[x]] = 100 * g[f"found_{x}"] / g[f"n_{x}"].replace(0, np.nan)
        t = t.reset_index()
        t.to_csv(OUT / "lab_policies.csv", index=False)
        print("[X2 검사 정책]"); print(t.round(1).to_string(index=False))
        # 같은 검사량 비교: 하루 단위 P3 − P0 검출 차이의 부트스트랩 구간
        day = pdf.assign(found=pdf[[f"found_{x}" for x in TYPES]].sum(1)).pivot_table(
            index=["product", "model", "day"], columns="policy", values=["found", "defects"], aggfunc="sum")
        rng = np.random.default_rng(SEED)
        rows = []
        for (prod, mdl), g2 in day.groupby(level=[0, 1]):
            dd = g2[("defects", "P0 무작위(P3와 같은 검사량)")].to_numpy()
            for a, b in (("P3 P2+습도가중 무작위1%", "P0 무작위(P3와 같은 검사량)"), ("P4 P3+추가 센서", "P0' 무작위(P4와 같은 검사량)")):
                fa, fb = g2[("found", a)].to_numpy(), g2[("found", b)].to_numpy()
                bs = [((fa[i] - fb[i]).sum() / dd[i].sum()) for i in (rng.integers(len(dd), size=len(dd)) for _ in range(1000))]
                rows.append({"product": prod, "model": mdl, "비교": f"{a.split()[0]} − 같은 검사량 무작위", "검출 차이 %p": 100 * (fa - fb).sum() / dd.sum(),
                             "5%": 100 * np.percentile(bs, 5), "95%": 100 * np.percentile(bs, 95)})
        gt = pd.DataFrame(rows)
        gt.to_csv(OUT / "lab_policy_gain.csv", index=False)
        print("[같은 검사량 무작위 대비]"); print(gt.round(1).to_string(index=False))


def conditions(models):
    rows = []
    for prod in ("CN7", "RG3"):
        dets = {n: det.load(n, prod) for n in models}
        for cname, over in CONDITIONS.items():
            for k, d in enumerate(days(prod, N_COND, SEED + 7, randomize=False, **over)):     # 조건끼리 같은 난수 흐름
                sc = detector_scores(d, dets)
                truth = run_day(d, {})["_defect"]
                r0 = {"product": prod, "condition": cname, "day": k, "shots": len(d.X), **{f"n_{t}": int(truth[:, j].sum()) for j, t in enumerate(TYPES)}}
                for n, m in dets.items():
                    o = run_pol(d, sc[n], m.thr, POL["P2 P1+교체·기동후30"], k)
                    rows.append({**r0, "model": n, "inspected": o["inspected"], "found": sum(o[f"found_{t}"] for t in TYPES), "defects": o["defects"]})
        print(f"  {prod} 완료", flush=True)
    c = pd.DataFrame(rows)
    g = c.groupby(["product", "condition", "model"], sort=False).sum(numeric_only=True)
    t = pd.DataFrame({"불량/1000샷": 1000 * g["defects"] / g["shots"]})
    for x in TYPES:
        t[TYPE_KO[x]] = 1000 * g[f"n_{x}"] / g["shots"]
    t["P2 검사량 %"] = 100 * g["inspected"] / g["shots"]
    t["P2 검출 %"] = 100 * g["found"] / g["defects"]
    t = t.reset_index()
    t.to_csv(OUT / "lab_conditions.csv", index=False)
    pd.set_option("display.width", 250)
    print("[X3 조건 실험]"); print(t.round(2).to_string(index=False))


def main():
    arg = next((a.split("=")[1] for a in sys.argv if a.startswith("--models=")), None)
    models = arg.split(",") if arg else list(det.REGISTRY)
    step = next((a for a in sys.argv[1:] if not a.startswith("--")), "all")
    if step in ("models", "policies", "all"):
        models_and_policies(models, do_models=step in ("models", "all"), do_pol=step in ("policies", "all"))
    if step in ("conditions", "all"):
        conditions(models)


if __name__ == "__main__":
    main()
