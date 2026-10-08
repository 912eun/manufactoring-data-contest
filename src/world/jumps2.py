"""월드 모델 v10 현실성 판정 (보고서 4.2.3). python -m src.world.jumps2

설계 (2026-10-07, 결과 보기 전 고정)
  판정 표본: 전용 난수(seed 2026)로 한 번 뽑아 outputs/world/jumps/eval_sets.csv에 저장 (실행마다 표본이 바뀌지 않게)
    dev_A, dev_B = 학습에 쓰지 않은 같은 공장 사출기(보류 흐름)를 흐름 단위로 반분(seed 42)한 두 절반에서 각 40세션 (92샷 이상)
  생성    : 앞 32샷 실측 문맥 → 이어서 최대 300샷 생성, 생성 시드 3개(11·12·13)
  지표    : world.v9.evaluate — 흔들림 비율(G1), 순변화 비율, 구분 점수(TimeGAN식, 특징 기반 분류기 균형 정확도 − 0.5)
            + 건수 기준 급변 비율(생성 급변 수 / 실측 급변 수, 세션 부트스트랩 90%)
  기준    : 비율 0.5~2배, 구분 점수 < 0.2
결과: outputs/world/jumps/compare_dev.csv
"""
import numpy as np
import pandas as pd

from . import v4, v9
from .model import OUT as WOUT

OUT = WOUT / "jumps"
SEEDS = (11, 12, 13)


def jump_thr():
    """학습 흐름의 변수별 |Δz| 99.9% 분위수."""
    df = pd.read_parquet(WOUT / "shots.parquet", columns=["stream", "session", "split"] + v9.ZC)
    tr = df[(df["split"] == "train") & ~df["stream"].str.startswith("OURS")]
    d = tr.groupby(["stream", "session"])[v9.ZC].diff().abs().to_numpy()
    d[d >= 50] = np.nan
    return np.nanquantile(d, 0.999, axis=0).astype(np.float32)


def jump_counts(S, model, rng, dthr, cyc, reps=2):
    """건수 기준 급변 비율과 세션 부트스트랩 90%."""
    rj, gj = [], []
    for s in S:
        n = len(s["z"]) - v9.CTX
        rj.append(((np.abs(np.diff(s["z"][v9.CTX - 1:, cyc], axis=0)) > dthr[cyc]) & s["m"][v9.CTX:][:, cyc]).any(1).sum())
        g = 0.0
        for _ in range(reps):
            z = v9.rollout(model, s, n, rng)
            z = np.round(z / s["r"]) * s["r"]
            g += ((np.abs(np.diff(z[v9.CTX - 1:, cyc], axis=0)) > dthr[cyc]) & s["m"][v9.CTX - 1, cyc]).any(1).sum() / reps
        gj.append(g)
    rj, gj = np.array(rj, float), np.array(gj)
    bs = [gj[i].sum() / max(rj[i].sum(), 0.5) for i in (rng.integers(len(rj), size=len(rj)) for _ in range(2000))]
    return {"real_jumps": int(rj.sum()), "sim_jumps": round(float(gj.sum()), 1), "jump_count_ratio": float(gj.sum() / max(rj.sum(), 0.5)),
            "jcr_5%": float(np.percentile(bs, 5)), "jcr_95%": float(np.percentile(bs, 95))}


def make_sets(df):
    f = OUT / "eval_sets.csv"
    if f.exists():
        return pd.read_csv(f)
    rng = np.random.default_rng(v9.SEED)
    va = df[df["split"] == "val"]
    streams = sorted(va["stream"].unique())
    A = set(rng.choice(streams, len(streams) // 2, replace=False))     # world.v10.split_select와 같은 흐름 분할
    r2 = np.random.default_rng(2026)
    rows = []
    for name, keep in (("dev_A", lambda s: s in A), ("dev_B", lambda s: s not in A)):
        L = va[va["stream"].map(keep)].groupby(["stream", "session"]).size()
        ks = [k for k, n in L.items() if n >= 92]
        for i in r2.choice(len(ks), min(40, len(ks)), replace=False):
            rows.append({"set": name, "stream": ks[i][0], "session": ks[i][1]})
    t = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    t.to_csv(f, index=False)
    return t


def build_starts(df, sets, name, res):
    S = []
    for _, r in sets[sets["set"] == name].iterrows():
        g = df[(df["stream"] == r["stream"]) & (df["session"] == r["session"])].iloc[:32 + 300]
        zz = g[v9.ZC].to_numpy(np.float32)
        S.append({"stream": r["stream"], "session": r["session"], "z": np.nan_to_num(zz), "m": ~np.isnan(zz),
                  "gap": np.log1p(np.nan_to_num(g["gap_s"].to_numpy(np.float32), nan=0).clip(0, 1800)) / 7, "r": res[r["stream"]]})
    return S


def main():
    from src.simulator.streams import CYC
    df = pd.read_parquet(WOUT / "shots.parquet", columns=["stream", "session", "split", "ts", "gap_s"] + v9.ZC)
    sets = make_sets(df)
    res = v4.stream_res()
    model = v9.load9(2000)
    out = []
    for name in ("dev_A", "dev_B"):
        S = build_starts(df, sets, name, res)
        keys = list(zip(sets.loc[sets["set"] == name, "stream"], sets.loc[sets["set"] == name, "session"]))
        ref = df[df.set_index(["stream", "session"]).index.isin(keys)]
        dd = ref.groupby(["stream", "session"])[v9.ZC].diff().abs().to_numpy()
        dd[dd >= 50] = np.nan
        dthr = np.nanquantile(dd, 0.999, axis=0)                       # 그 표본의 실측 99.9% (지표 정의는 v9.evaluate와 같은 방식)
        print(f"{name}: 세션 {len(S)}개", flush=True)
        for sd in SEEDS:
            rng = np.random.default_rng(sd)
            e = v9.evaluate(S, model, rng, dthr)
            jc = jump_counts(S, model, rng, dthr, CYC)
            out.append({"set": name, "seed": sd, **{k: e[k] for k in ("G1", "G3", "net_ratio", "disc")}, **jc})
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in out[-1].items()}, flush=True)
    t = pd.DataFrame(out)
    t.to_csv(OUT / "compare_dev.csv", index=False)
    pd.set_option("display.width", 250)
    print(t.groupby("set")[["G1", "jump_count_ratio", "jcr_5%", "jcr_95%", "net_ratio", "disc"]].mean().round(3).to_string())


if __name__ == "__main__":
    import src.world.v10  # noqa: F401  (v9 설정을 v10으로)
    main()
