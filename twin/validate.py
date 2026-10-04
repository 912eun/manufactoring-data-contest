"""시뮬레이터 검증: 실제 CN7 데이터의 핵심 특징을 같은 계산으로 재현하는가. python -m twin.validate

비교 항목 (실제와 시뮬레이션에 같은 함수 적용)
  V1 변수별 블록(세션) 간 분산 비율 η² ≥ 0.5인 변수 수
  V2 세션 적응형 급변 점수 > 6인 양품 샷 비율 (경보율)
  V3 불량 유형별 점수 중앙값: 가스는 양품과 비슷하고(안 보임), 급변 미성형은 큼
  V4 가스 샷 중 ±10샷 안에 미성형이 있는 비율 vs 무작위 기대
  V5 불량률 (1,000샷당)과 유형 구성. 실제는 라벨 구간(불량이 몰린 구간)과 로트 ERR 두 기준
주의: 시뮬레이터는 일부 값을 이 데이터로 보정했으므로 V1·V2는 '보정 확인'이다. V3·V4는 메커니즘 가정의 결과.
결과: outputs/twin/validation.csv
"""
import numpy as np
import pandas as pd

from src.cleaning import load_labeled_rows
from src.config import BLOCK_GAP_MIN, OUT_DIR
from .policy import run_day
from .sim import FEATS, Params, adaptive_score, generate_day

N_DAYS, THR = 150, 6.0


def eta2(X: np.ndarray, block: np.ndarray) -> np.ndarray:
    df = pd.DataFrame(X)
    tot = ((df - df.mean()) ** 2).sum()
    g = df.groupby(block)
    btw = (g.size().to_numpy()[:, None] * (g.mean() - df.mean()) ** 2).sum()
    return (btw / tot.replace(0, np.nan)).fillna(1).to_numpy()


def cooccur(gas: np.ndarray, short: np.ndarray, block: np.ndarray, n=10) -> tuple[float, float]:
    hit = tot = exp = 0
    for b in np.unique(block):
        ix = np.where(block == b)[0]
        g, s = gas[ix] & ~short[ix], np.where(short[ix])[0]
        tot += g.sum()
        near = np.zeros(len(ix), bool)
        for j in s:
            near[max(0, j - n):j + n + 1] = True
        hit += (g & near).sum()
        exp += near.mean() * g.sum()
    return hit / max(tot, 1), exp / max(tot, 1)


def real_stats() -> dict:
    u = pd.read_parquet(OUT_DIR / "data" / "unlabeled_shots.parquet")
    lab = pd.read_parquet(OUT_DIR / "data" / "labeled_shots.parquet")
    s = pd.concat([u.assign(lab=0), lab.assign(lab=1)]).drop_duplicates(["product", "ts"], keep="last")
    s = s[s["product"] == "CN7"].sort_values("ts").reset_index(drop=True)
    s["sess"] = (s["ts"].diff().dt.total_seconds() / 60 > BLOCK_GAP_MIN).cumsum()
    keep = s.groupby("sess")["ts"].transform("size") >= 50
    s = s[keep].reset_index(drop=True)
    sc = adaptive_score(s[FEATS].to_numpy(float), s["sess"].to_numpy())
    r = load_labeled_rows().query("y == 1 and product == 'CN7'").groupby("ts")["Reason"].agg(lambda x: "+".join(sorted(set(x))))
    s["reason"] = s["ts"].map(r).fillna("")
    L = s["lab"] == 1
    gas, short = s["reason"].str.contains("가스").to_numpy(), s["reason"].str.contains("미성형").to_numpy()
    good = (L & (s["reason"] == "")).to_numpy() & (s.groupby("sess").cumcount() >= 20).to_numpy()
    co, ex = cooccur(gas[L.to_numpy()], short[L.to_numpy()], s.loc[L, "sess"].to_numpy())
    return {"V1_eta2_ge_0.5": int((eta2(s[FEATS].to_numpy(float), s["sess"].to_numpy()) >= 0.5).sum()),
            "V2_good_alarm_%": 100 * (sc[good] > THR).mean(),
            "V3_score_good": np.median(sc[good]), "V3_score_gas": np.median(sc[gas & ~short]),
            "V3_score_short_machine": np.median(sc[short & (sc > 0)]) if (short & (sc > 0)).any() else np.nan,
            "V4_gas_near_short": co, "V4_random_expect": ex,
            "V5_defects_per_1000(labeled windows)": 1000 * (s.loc[L, "reason"] != "").mean(),
            "V5_gas_share": gas[L.to_numpy()].sum() / max((s.loc[L, "reason"] != "").sum(), 1)}


def sim_stats(p: Params | None = None, n_days=N_DAYS, seed=0) -> dict:
    p = p or Params()
    rng = np.random.default_rng(seed)
    rows, eta = [], []
    G, S, A, B, SC, GOOD = [], [], [], [], [], []
    for k in range(n_days):
        d = generate_day(rng, p)
        r = run_day(d, {})                      # 정비 없음 (실제 데이터의 정비 이력을 모르므로)
        D = r["_defect"]
        eta.append((eta2(d.X, d.session) >= 0.5).sum())
        G.append(D[:, 0]); S.append(D[:, 1] | D[:, 2]); A.append(D[:, 2]); B.append(d.session + 1000 * k); SC.append(d.score)
        GOOD.append(~D.any(1) & (d.pos >= 20))
        rows.append(r)
    G, S, A, B, SC, GOOD = map(np.concatenate, (G, S, A, B, SC, GOOD))
    df = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in rows])
    co, ex = cooccur(G, S, B)
    tot = df["defects"].sum()
    return {"V1_eta2_ge_0.5": float(np.median(eta)), "V2_good_alarm_%": 100 * (SC[GOOD] > THR).mean(),
            "V3_score_good": np.median(SC[GOOD]), "V3_score_gas": np.median(SC[G & ~S]),
            "V3_score_short_machine": np.median(SC[A & (SC > 0)]) if (A & (SC > 0)).any() else np.nan,
            "V4_gas_near_short": co, "V4_random_expect": ex,
            "V5_defects_per_1000": 1000 * tot / df["shots"].sum(), "V5_gas_share": df["n_gas"].sum() / tot,
            "V5_short_share": (df["n_short_vent"].sum() + df["n_short_machine"].sum()) / tot,
            "V5_startup_share": df["n_startup"].sum() / tot}


def main() -> None:
    out = OUT_DIR / "twin"
    out.mkdir(parents=True, exist_ok=True)
    real, sim = real_stats(), sim_stats(Params())
    t = pd.DataFrame({"real_CN7": pd.Series(real), "sim_nominal": pd.Series(sim)})
    t.to_csv(out / "validation.csv")
    pd.set_option("display.width", 200)
    print(t.round(3).to_string())


if __name__ == "__main__":
    main()
