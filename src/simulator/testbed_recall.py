"""시험장 Recall@검사비율 (팀 주지표와 같은 정의). python -m src.simulator.testbed_recall [--days=N]

설정 (2026-10-07, 결과 보기 전 고정)
  시험장   : src.simulator.testbed --v5와 같은 구성·시드 (월드 모델 v10 + 벤트 v2 + history matching v5, 10일마다 세트 교체), 제품당 150일
  지표     : docs/guide/EVALUATION_METRICS.md. 하루(가상 1,300샷 안팎)마다 탐지 점수 상위 k%를 검사 → Recall = 검사에 든 불량 샷 / 전체 불량 샷
             k = 1·5·10·20·50% (팀 기준 10·20·50% + 현장 여력에 가까운 1·5%). 동점은 남은 예산을 균등 분배(src.metrics.inclusion_prob)
             점수가 없는 샷(세션 시작 기준 부족, NaN)은 가장 낮은 점수로 둠
  기준선   : 무작위 검사 = k (Lift@k = Recall@k ÷ k)
  불확실성 : 하루 단위 부트스트랩 95% (블록 재추출, 가이드 부록 ③). 유형별 Recall@10%도 보고
  불량     : 시험장 참값(twin 메커니즘). 가스·벤트 미성형은 공정값 신호가 없도록 만든 유형
결과: outputs/simulator/wm_recall.csv, wm_recall_types.csv, wm_recall_days.csv.gz
"""
import sys

import numpy as np
import pandas as pd

from src.config import FEATS, OUT_DIR, SEED
from src.metrics import inclusion_prob
from src.simulator.day import run_day
from src.simulator.priors import PRIORS
from . import detectors as det
from .policies import TYPES, TYPE_KO
from .real_eval import OUT
from .testbed import contexts, make_day, world

KS = (0.01, 0.05, 0.10, 0.20, 0.50)


def main(n_days=150, names=None, tag=""):
    from src.simulator.streams import ours, z_stats
    NAMES = names or list(det.REGISTRY)
    TAG = tag + "_" if tag else ""
    v9, model = world()
    stats = z_stats(ours())
    H = pd.read_csv(OUT_DIR / "simulator" / "v5" / "hm_accepted.csv")
    extra = [c for c in ("pm_interval", "lot_sd", "ep_len_max", "ep_len_min", "moist_len", "k_share") if c in H.columns]
    ens = H[["set"] + list(PRIORS) + extra].to_dict("records")
    rows = []
    for prod in ("CN7", "RG3"):
        dets = {n: det.load(n, prod) for n in NAMES}
        ctxs = contexts(prod)
        rng = np.random.default_rng(SEED + (0 if prod == "CN7" else 1))
        V = since_pm = th_run = None
        for k in range(n_days):
            th = ens[rng.integers(len(ens))]
            if k % 10 == 0 or V is None:                                # wm_lab --v5와 같은 벤트 이어 가기
                th_run = th; V, since_pm = rng.uniform(0, th["vent_rate"] * th["pm_interval"]), rng.uniform(0, th["pm_interval"])
            th = th_run
            if since_pm >= th["pm_interval"]:
                V, since_pm = 0.0, 0
            d = make_day(prod, th, rng, v9, model, ctxs, stats, V)
            V += th["vent_rate"] * len(d.X); since_pm += len(d.X)
            truth = run_day(d, {})["_defect"]
            bad = truth.any(1)
            Xdf = pd.DataFrame(d.X, columns=FEATS)
            for n, mdl in dets.items():
                sc = mdl.score(Xdf, d.session)
                sc = np.where(np.isfinite(sc), sc, -1e9)
                for kk in KS:
                    pi = inclusion_prob(sc, kk)
                    r = {"product": prod, "model": n, "day": k, "set": th["set"], "k": kk, "defects": int(bad.sum()), "found": float((pi * bad).sum())}
                    for j, t in enumerate(TYPES):
                        r[f"n_{t}"], r[f"f_{t}"] = int(truth[:, j].sum()), float((pi * truth[:, j]).sum())
                    rows.append(r)
            if (k + 1) % 10 == 0:
                print(f"  {prod} {k + 1}/{n_days}일", flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(OUT / f"{TAG}wm_recall_days.csv.gz", index=False)
    brng = np.random.default_rng(SEED)
    out = []
    for (prod, n, kk), g in R.groupby(["product", "model", "k"]):
        f, dd = g["found"].to_numpy(), g["defects"].to_numpy()
        bs = [f[i].sum() / dd[i].sum() for i in (brng.integers(len(g), size=len(g)) for _ in range(1000))]
        rec = f.sum() / dd.sum()
        out.append({"product": prod, "model": n, "검사비율": kk, "Recall": rec, "95% 하한": np.percentile(bs, 2.5), "95% 상한": np.percentile(bs, 97.5),
                    "Lift": rec / kk, "불량 샷": int(dd.sum()), "일수": len(g)})
    T = pd.DataFrame(out)
    T.to_csv(OUT / f"{TAG}wm_recall.csv", index=False)
    g10 = R[R["k"] == 0.10].groupby(["product", "model"]).sum(numeric_only=True)
    ty = pd.DataFrame({TYPE_KO[t]: g10[f"f_{t}"] / g10[f"n_{t}"].replace(0, np.nan) for t in TYPES})
    ty["불량 구성(샷)"] = [" / ".join(f"{TYPE_KO[t]} {int(r[f'n_{t}'])}" for t in TYPES) for _, r in g10.iterrows()]
    ty.reset_index().to_csv(OUT / f"{TAG}wm_recall_types.csv", index=False)
    pd.set_option("display.width", 250)
    print("[시험장 Recall@검사비율 (하루 단위, 하루 부트스트랩 95%)]")
    print(T.pivot_table(index=["product", "model"], columns="검사비율", values="Recall").round(3).to_string())
    print(T.round(3).to_string(index=False))
    print("[유형별 Recall@10%]"); print(ty.round(3).to_string())


if __name__ == "__main__":
    arg = lambda k, d: next((a.split("=")[1] for a in sys.argv if a.startswith(f"--{k}=")), d)
    m = arg("models", None)
    main(int(arg("days", 150)), m.split(",") if m else None, arg("tag", ""))
