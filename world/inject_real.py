"""팀원 AE 감도 시험: 실제 정상 세션에 급변 주입. python -m world.inject_real

시뮬레이터(v3)는 300샷 동안 무작위 보행처럼 떠내려가(속도 산포 실제의 10배, AE 점수 300배) 주입 시험에 부적합 → 실제 데이터로 대체.
설정 (2026-10-04, 결과 보기 전 고정)
  세션 : CN7·RG3 실제 정제 샷(비라벨 + 제공 기간 라벨 + 외삽) 중 60샷 이상 세션. 라벨 불량 샷 ±10샷이 들어간 구간은 주입 위치에서 제외
  주입 : 10/16 미성형 실측 원값 변화(twin.sim.A_SHIFT)를 ×0.25/0.5/1/2, 1~3샷, 세션의 21번째 샷 이후 무작위 위치. 세션마다 10회
  AE   : world.pipeline_v3.TeamAE (run_eval_ae.py와 같은 설정)
  보고 : 주입 없는 양품 샷 경고율, 주입 시작부터 0/2/5샷 안 경고 비율(감도). 크기 ×1 = 실제 10/16 사건 크기
결과: outputs/world/inject_real.csv
"""
import numpy as np
import pandas as pd

from src.config import OUT_DIR, SEED
from twin.sim import A_SHIFT
from .pipeline_v3 import CYCLE, TeamAE

SCALES, LENS, REPS = (0.25, 0.5, 1.0, 2.0), (1, 2, 3), 10


def main():
    rng = np.random.default_rng(SEED)
    parts = [pd.read_parquet(OUT_DIR / "data" / f"{n}_shots.parquet") for n in ("unlabeled", "labeled", "external")]
    s = pd.concat(parts, ignore_index=True).drop_duplicates(["product", "ts"], keep="last")
    s = s[s["setting_ok"]].sort_values(["product", "ts"]).reset_index(drop=True)
    s["y"] = s["y"].fillna(0)
    shift = np.array([A_SHIFT.get(c, 0.0) for c in CYCLE])
    rows, fa = [], []
    for prod, g in s.groupby("product"):
        ae = TeamAE(prod)
        g = g.reset_index(drop=True)
        g["sess"] = (g["ts"].diff().dt.total_seconds() / 60 > 30).cumsum()
        bad = np.zeros(len(g), bool)
        for i in np.where(g["y"] == 1)[0]:
            bad[max(0, i - 10):i + 11] = True
        X = g[CYCLE].to_numpy(float)
        sess = g["sess"].to_numpy()
        base = ae.ratio(ae.score(X), sess)
        good = (g["y"] == 0).to_numpy() & ~np.isnan(base)
        fa.append({"product": prod, "good_shots": int(good.sum()), "warn_%": 100 * np.mean(base[good] > ae.thr)})
        for ss, idx in g.groupby("sess").indices.items():
            if len(idx) < 60:
                continue
            cand = [i for i in idx[20:-6] if not bad[i]]
            if not cand:
                continue
            for _ in range(REPS):
                t0 = int(rng.choice(cand))
                for sc in SCALES:
                    for L in LENS:
                        Xi = X[idx].copy()
                        k = t0 - idx[0]
                        Xi[k:k + L] += sc * shift
                        r = ae.ratio(ae.score(Xi), np.zeros(len(idx), int))
                        hit = np.where(np.nan_to_num(r[k:k + 6]) > ae.thr)[0]
                        rows.append({"product": prod, "scale": sc, "length": L, "lag": int(hit[0]) if len(hit) else 99})
    r = pd.DataFrame(rows)
    out = r.groupby(["product", "scale"]).agg(n=("lag", "size"), within0=("lag", lambda x: (x <= 0).mean()),
                                              within2=("lag", lambda x: (x <= 2).mean()), within5=("lag", lambda x: (x <= 5).mean())).reset_index()
    out.to_csv(OUT_DIR / "world" / "inject_real.csv", index=False)
    print("[주입 없는 양품 샷 AE 경고율]"); print(pd.DataFrame(fa).round(2).to_string(index=False))
    print("[실제 정상 세션 주입 감도: 팀원 AE] 주입 시작부터 n샷 안 경고 비율 (×1 = 10/16 실제 사건 크기)")
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
