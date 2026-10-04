"""급변 전조 비교: 시뮬레이터가 만든 급변 직전 흐름 vs 실제 데이터의 급변 직전 흐름. python -m world.precursor_compare
같은 정의(변수별 |Δz| > 실제 99.9%)로 급변 샷을 찾고, 직전 20샷의 수준·추세를 '급변 없는 같은 길이 구간'과 비교(표준화 평균 차).
시뮬과 실제의 효과 크기 벡터가 비슷하면(순위상관) 시뮬레이터가 실제 전조를 학습한 것으로 본다. 이탈은 모델 드리프트라 제외.
결과: outputs/world/precursor_compare.csv
"""
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from src.config import FEATS, SEED
from .explore import CYC, HIST, best_model, calib, rollout
from .model import OUT, load_sessions

W = 20


def effect(windows_ev, windows_no):
    a, b = np.array(windows_ev), np.array(windows_no)
    return (a.mean(0) - b.mean(0)) / np.sqrt((a.var(0) + b.var(0)) / 2 + 1e-9), len(a), len(b)


def feats(z, t):
    w = z[t - W:t]
    return np.r_[w.mean(0), w[-5:].mean(0) - w[:5].mean(0)]


def main():
    model = best_model()
    zthr, dthr, _ = calib(model)
    rng = np.random.default_rng(SEED)
    sess = [s for s in load_sessions("val") if len(s[0]) >= 64] + [s for s in load_sessions("train") if len(s[0]) >= 64]
    real_ev, real_no, sim_ev, sim_no = [], [], [], []
    for x, z, m in sess:
        cm = m[0, CYC]
        # 실제
        jv = ((np.abs(np.diff(z[:, CYC], axis=0)) > dthr[CYC]) & cm).any(1)
        jv = np.r_[False, jv]
        for t in np.where(jv)[0]:
            if t >= W + 1 and not jv[t - W:t].any():
                real_ev.append(feats(z, t))
        quiet = [t for t in range(W + 1, len(z)) if not jv[t - W:t + 1].any()]
        if quiet:
            real_no.append(feats(z, quiet[rng.integers(len(quiet))]))
        # 시뮬 (시작점마다 5회)
        for _ in range(5):
            Zg, _ = rollout(model, x[:HIST], m[0], rng, 300)
            zz = np.vstack([z[HIST - 1:HIST], Zg])
            js = np.r_[False, ((np.abs(np.diff(zz[:, CYC], axis=0)) > dthr[CYC]) & cm).any(1)][1:]
            for t in np.where(js)[0]:
                if t >= W and not js[t - W:t].any():
                    sim_ev.append(feats(Zg, t)); break
            q = [t for t in range(W, len(Zg)) if not js[t - W:t + 1].any()]
            if q:
                sim_no.append(feats(Zg, q[rng.integers(len(q))]))
    er, nr1, nr0 = effect(real_ev, real_no)
    es, ns1, ns0 = effect(sim_ev, sim_no)
    cols = [f"lvl_{c}" for c in FEATS] + [f"trend_{c}" for c in FEATS]
    t = pd.DataFrame({"feature": cols, "real": er, "sim": es})
    t = t[np.isfinite(t["real"]) & np.isfinite(t["sim"])]
    rho, p = spearmanr(t["real"], t["sim"])
    # 순열: 특징 이름을 섞은 무작위 대응
    null = [spearmanr(t["real"], rng.permutation(t["sim"].to_numpy())).statistic for _ in range(2000)]
    pp = (1 + (np.array(null) >= rho).sum()) / 2001
    t.to_csv(OUT / "precursor_compare.csv", index=False)
    print(f"급변 직전 구간: 실제 {nr1}개(대조 {nr0}), 시뮬 {ns1}개(대조 {ns0})")
    print(f"전조 효과 크기의 시뮬-실제 순위상관 ρ = {rho:.2f} (특징 순서 섞기 순열 p = {pp:.4f})")
    t["avg"] = (t["real"] + t["sim"]) / 2
    print(t.reindex(t["avg"].abs().sort_values(ascending=False).index).head(12).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
