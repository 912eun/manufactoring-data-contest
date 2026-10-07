"""탐지 모델 시험 틀 (모델 플러그인: bench/detectors.py). python -m bench.run [falsealarm|inject|all] [--models=ae,iforest]

시험장 선택 (2026-10-07, bench.sim gate): 학습형 생성 시뮬레이터(free·anchored·anchored_q)는 현실성 기준 미통과
  → 사전 규칙대로 replay(실측 정상 세션 재생 + 고장 주입)를 쓴다.

설정 (2026-10-07, 결과 보기 전 고정)
  공통     : 탐지 모델은 제품별로 첫 라벨 직전 30일 비라벨 샷으로 학습, 임계는 그 안의 마지막 20% 점수 99.5% (라벨 미사용)
             세션 = 30분 넘게 끊기면 새 세션. 샷 흐름 = 비라벨 + 제공 라벨 + 외삽 (같은 샷은 라벨 쪽 우선)
  E1 오경보: 실제 양품 샷 경고율과 불량 유형별 경고 수. 구간 = 보간(제공 기간 라벨) / 외삽(10/27~11/06)을 따로
             (외삽 결과로 모델·임계를 고르지 않는다. 보고만)
  E2 감도  : 모든 비교 모델의 학습 구간 밖 60샷 이상 세션 (2026-10-07 수정, 이전: 30일 창 밖. 이전 결과 outputs/bench/pre_final/). 라벨 불량 ±10샷은 주입 위치에서 제외. 세션 21번째 샷 이후 무작위 위치에
             10/16 CN7 미성형 실측 변화(twin.sim.A_SHIFT, 원값)를 ×0.25/0.5/1/2 크기, 1~3샷 길이로 넣음. 세션마다 10회
             보고: 주입 시작부터 0/2/5샷 안 경고 비율 + 같은 세션 주입 없는 경고율. '감도'이지 실제 Recall이 아님
             가스(B형)는 공정값 흔적이 없어(04~09 문서) 주입할 패턴이 없음 → E1의 가스 샷 경고율로만 보고
결과: outputs/bench/{e1_falsealarm.csv, e1_by_reason.csv, e2_inject.csv}
"""
import sys

import numpy as np
import pandas as pd

from src.cleaning import load_external_rows, load_labeled_rows
from src.config import FEATS, OUT_DIR, SEED
from twin.sim import A_SHIFT
from . import detectors as det

OUT = OUT_DIR / "bench"
SCALES, LENS, REPS = (0.25, 0.5, 1.0, 2.0), (1, 2, 3), 10


def shot_stream() -> pd.DataFrame:
    d = OUT_DIR / "data"
    parts = [pd.read_parquet(d / "unlabeled_shots.parquet").assign(period="unlabeled"),
             pd.read_parquet(d / "labeled_shots.parquet").assign(period="interp"),
             pd.read_parquet(d / "external_shots.parquet").assign(period="extrap")]
    s = pd.concat(parts, ignore_index=True).drop_duplicates(["product", "ts"], keep="last")
    s = s[s["setting_ok"]].sort_values(["product", "ts"]).reset_index(drop=True)
    rows = pd.concat([load_labeled_rows(), load_external_rows()])
    reason = rows.query("y == 1").groupby(["product", "ts"])["Reason"].agg(lambda r: "+".join(sorted(set(r))))
    s = s.merge(reason.rename("reason"), on=["product", "ts"], how="left")
    s["session"] = s.groupby("product")["ts"].transform(lambda t: det.sessions_of(t))
    return s


def score_all(s: pd.DataFrame, models) -> pd.DataFrame:
    out = []
    for prod, g in s.groupby("product"):
        g = g.copy()
        for n in models:
            d = det.load(n, prod)
            g[f"s_{n}"] = d.score(g[FEATS], g["session"].to_numpy())
            g[f"w_{n}"] = g[f"s_{n}"] > d.thr
        out.append(g)
    return pd.concat(out)


def falsealarm(s, models):
    a = score_all(s, models)
    lab = a[a["period"].isin(["interp", "extrap"])]
    rows, rr = [], []
    for (prod, per), g in lab.groupby(["product", "period"]):
        good = g["y"] == 0
        for n in models:
            ok = g[f"s_{n}"].notna()
            rows.append({"product": prod, "period": per, "model": n, "good_shots": int((good & ok).sum()),
                         "undecided_%": 100 * (~ok).mean(), "false_alarm_%": 100 * g.loc[good & ok, f"w_{n}"].mean(),
                         "defects": int((g["y"] == 1).sum()), "defects_warned": int(g.loc[g["y"] == 1, f"w_{n}"].sum())})
            for r, b in g[g["y"] == 1].groupby("reason"):
                rr.append({"product": prod, "period": per, "model": n, "reason": r, "warned": f"{int(b[f'w_{n}'].sum())}/{len(b)}"})
    t, tr = pd.DataFrame(rows), pd.DataFrame(rr)
    t.to_csv(OUT / "e1_falsealarm.csv", index=False); tr.to_csv(OUT / "e1_by_reason.csv", index=False)
    print("[E1] 실제 양품 오경보율 (임계 = 학습 30일 안에서만 결정)"); print(t.round(2).to_string(index=False))
    print(tr.pivot_table(index=["product", "period", "reason"], columns="model", values="warned", aggfunc="first").to_string())
    return a


def inject(s, models):
    rng = np.random.default_rng(SEED)
    rows, base = [], []
    for prod, g in s.groupby("product"):
        dets = {n: det.load(n, prod) for n in models}
        inside = np.zeros(len(g), bool)                                 # 모든 모델의 학습 구간 밖 세션만 (2026-10-07 수정: final_ae RG3는
        for d in dets.values():                                         #  첫 라벨 이전 전체로 학습해 30일 창 밖 세션도 학습 데이터였음)
            inside |= ((g["ts"] >= d.span[0]) & (g["ts"] <= d.span[1])).to_numpy()
        g = g[~inside].reset_index(drop=True)
        bad = np.zeros(len(g), bool)
        for i in np.where(g["y"] == 1)[0]:
            bad[max(0, i - 10):i + 11] = True
        shift = np.array([A_SHIFT.get(c, 0.0) for c in FEATS])
        for ss, idx in g.groupby("session").indices.items():
            if len(idx) < 60:
                continue
            X0 = g.loc[idx, FEATS].reset_index(drop=True)
            sess = np.zeros(len(idx), int)
            s0 = {n: d.score(X0, sess) for n, d in dets.items()}
            ok = ~bad[idx]
            for n, d in dets.items():
                v = s0[n][ok]
                base.append({"product": prod, "model": n, "shots": int(np.isfinite(v).sum()), "warn": int(np.nansum(v > d.thr))})
            cand = [k for k in range(20, len(idx) - 6) if ok[k]]
            if not cand:
                continue
            for _ in range(REPS):
                k = int(rng.choice(cand))
                for sc in SCALES:
                    for L in LENS:
                        Xi = X0.copy()
                        Xi.iloc[k:k + L] += sc * shift
                        for n, d in dets.items():
                            hit = np.where(np.nan_to_num(d.score(Xi, sess)[k:k + 6]) > d.thr)[0]
                            rows.append({"product": prod, "model": n, "scale": sc, "length": L, "lag": int(hit[0]) if len(hit) else 99})
    r = pd.DataFrame(rows)
    out = r.groupby(["product", "model", "scale"]).agg(n=("lag", "size"), within0=("lag", lambda x: (x <= 0).mean()),
                                                       within2=("lag", lambda x: (x <= 2).mean()), within5=("lag", lambda x: (x <= 5).mean())).reset_index()
    b = pd.DataFrame(base).groupby(["product", "model"])[["shots", "warn"]].sum()
    b["base_warn_%"] = 100 * b["warn"] / b["shots"]
    out = out.merge(b["base_warn_%"].reset_index(), on=["product", "model"])
    out.to_csv(OUT / "e2_inject.csv", index=False)
    print("[E2] 고장 주입 감도 (replay, 모든 모델의 학습 구간 밖 세션; ×1 = 10/16 실제 사건 크기)"); print(out.round(3).to_string(index=False))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    arg = next((a.split("=")[1] for a in sys.argv if a.startswith("--models=")), None)
    models = arg.split(",") if arg else list(det.REGISTRY)
    step = next((a for a in sys.argv[1:] if not a.startswith("--")), "all")
    s = shot_stream()
    if step in ("falsealarm", "all"):
        falsealarm(s, models)
    if step in ("inject", "all"):
        inject(s, models)


if __name__ == "__main__":
    main()
