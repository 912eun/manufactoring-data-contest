"""급변 처리 방법 비교 (고정 판정 표본 + 반복). python -m world.jumps2 [dev|final]

배경 (2026-10-07): world/jumps.py v1~v5에서 판정 세션 표본이 앞선 난수 사용에 따라 실행마다 바뀌어(같은 B 절반에서 실측 급변 42건 ↔ 316건)
  비교에 잡음이 섞였음. 급변은 소수 세션에 몰려 지표 불확실성이 큼.
설계 (결과 보기 전 고정)
  판정 표본: 전용 난수(seed 2026)로 한 번 뽑아 outputs/world/jumps/eval_sets.csv에 저장
    dev_A, dev_B = 보류 흐름 반분(v10.split_select와 같은 흐름 분할)에서 각 40세션, dev_ours = CN7·RG3 대회 기간(~10/20) 92샷 이상 세션 전부
    final = CN7 외삽(10/27~) 92샷 이상 세션 전부 (마지막 독립 확인, 한 번만)
  방법:
    v10 : 월드 모델 v10 단독
    v5  : 학습 흐름 임계로 자르고, 과거 급변 궤적(최대 20샷)을 과거 비율로 재생. 이력 500샷 미만이면 v10
    v6  : v5와 같되 임계를 흐름별(직전 5,000샷의 변수별 |Δz| 99.9% 분위수)로 — 조용한 흐름의 과다 급변 대응
  반복: 생성 시드 3개. 지표 = v9.evaluate(흔들림·급변률·순변화·구분) + 건수 기준 급변 비율(세션 부트스트랩 90%)
    v7  : 흐름별 임계(v6와 같음)로 자르기만, 사건 재생 없음 (dev 결과 확인 후 추가: 조용한 흐름 CN7·RG3 과다 급변 5.9배 대응. dev_ours에서만 확인)
  마지막 확인(final): 선택 방법(v10) + v7(dev_ours 점수가 v10보다 낮으면) — final 결과를 보기 전 고정
  선택: dev 세 표본의 점수 평균 최소 (점수 = |log 흔들림| + |log 급변 건수 비율| + |log 순변화| + 2 × 구분 점수, 시드 평균)
결과: outputs/world/jumps/compare_dev.csv, compare_final.csv
"""
import sys

import numpy as np
import pandas as pd

from . import jumps as J
from . import v4, v9
from .model import D, OUT as WOUT

OUT = WOUT / "jumps"
SEEDS = (11, 12, 13)


def load_df():
    df = pd.read_parquet(WOUT / "shots.parquet", columns=["stream", "session", "split", "ts", "gap_s"] + v9.ZC)
    return df


def make_sets(df):
    f = OUT / "eval_sets.csv"
    if f.exists():
        return pd.read_csv(f)
    rng = np.random.default_rng(v9.SEED)
    va = df[df["split"] == "val"]
    streams = sorted(va["stream"].unique())
    A = set(rng.choice(streams, len(streams) // 2, replace=False))     # v10.split_select와 같은 흐름 분할
    r2 = np.random.default_rng(2026)
    rows = []

    def sessions(sub):
        L = sub.groupby(["stream", "session"]).size()
        return [k for k, n in L.items() if n >= 92]
    for name, keep in (("dev_A", lambda s: s in A), ("dev_B", lambda s: s not in A)):
        ks = sessions(va[va["stream"].map(keep)])
        for i in r2.choice(len(ks), min(40, len(ks)), replace=False):
            rows.append({"set": name, "stream": ks[i][0], "session": ks[i][1]})
    ours = df[df["stream"].str.startswith("OURS")]
    for k in sessions(ours[ours["ts"] < "2020-10-21"]):
        rows.append({"set": "dev_ours", "stream": k[0], "session": k[1]})
    for k in sessions(ours[(ours["ts"] >= "2020-10-27") & (ours["stream"] == "OURS / CN7")]):
        rows.append({"set": "final", "stream": k[0], "session": k[1]})
    t = pd.DataFrame(rows); OUT.mkdir(parents=True, exist_ok=True); t.to_csv(f, index=False)
    return t


def build_starts(df, sets, name, res, thr, cyc):
    S = []
    for _, r in sets[sets["set"] == name].iterrows():
        sd = df[df["stream"] == r["stream"]]
        g = sd[sd["session"] == r["session"]].iloc[:32 + 300]
        zz = g[v9.ZC].to_numpy(np.float32)
        s = {"stream": r["stream"], "session": r["session"], "z": np.nan_to_num(zz), "m": ~np.isnan(zz),
             "gap": np.log1p(np.nan_to_num(g["gap_s"].to_numpy(np.float32), nan=0).clip(0, 1800)) / 7, "r": res[r["stream"]]}
        s["h5"] = J.history_v5(sd, r["session"], thr, cyc)
        s["h6"] = history_v6(sd, r["session"], thr, cyc)
        S.append(s)
    return S


def history_v6(stream_df, session, thr, cyc):
    z = stream_df[v9.ZC].to_numpy(np.float32); m = ~np.isnan(z); sess = stream_df["session"].to_numpy()
    i0 = np.where(sess == session)[0][0]
    lo = max(0, i0 - J.HIST)
    if i0 - lo < J.MINH:
        return None
    zz, mm, ss = np.nan_to_num(z[lo:i0]), m[lo:i0], sess[lo:i0]
    dz = np.abs(np.diff(zz, axis=0)); same = ss[1:] == ss[:-1]
    dz = np.where(mm[1:] & same[:, None], dz, np.nan); dz[dz >= 50] = np.nan
    thr_s = np.maximum(np.nan_to_num(np.nanquantile(dz, 0.999, axis=0), nan=float(np.nanmedian(thr))), 1e-3).astype(np.float32)
    Jm, ev = J.events_from(zz, mm, ss, thr_s, cyc)
    return (float(Jm.mean()), ev if len(ev) >= J.MINJ else None, thr_s)


def method_rollout(kind, orig, thr, cyc):
    def roll(model, s, n, rng):
        if kind == "v10":
            return orig(model, s, n, rng)
        h = s["h5"] if kind == "v5" else s["h6"]
        if h is None:
            return orig(model, s, n, rng)
        rate, ev = h[0], (None if kind == "v7" else h[1])
        cap_thr = thr if kind == "v5" else h[2]
        z = orig(model, s, n, rng)
        C = v9.CTX
        gen = z[C - 1:].copy()
        d = np.diff(gen, axis=0)
        cap = cap_thr * 0.99
        d[:, cyc] = np.clip(d[:, cyc], -cap[cyc], cap[cyc])
        gen = np.vstack([gen[:1], gen[:1] + np.cumsum(d, 0)])
        if ev:
            msk = s["m"][C - 1]
            for t in np.where(rng.random(n) < rate)[0]:
                tr_ = np.where(msk, ev[rng.integers(len(ev))], 0)
                k = min(len(tr_), n - t)
                gen[t + 1:t + 1 + k] += tr_[:k]
        z[C - 1:] = gen
        return z
    return roll


def evaluate_set(S, model, dthr, cyc, kinds, thr):
    orig = v9.rollout
    rows = []
    for kind in kinds:
        v9.rollout = method_rollout(kind, orig, thr, cyc)
        for sd in SEEDS:
            rng = np.random.default_rng(sd)
            e = v9.evaluate(S, model, rng, dthr)
            jc = J.jump_counts(S, model, rng, dthr, cyc, reps=2)
            score = abs(np.log(e["G1"])) + abs(np.log(max(jc["jump_count_ratio"], 1e-3))) + abs(np.log(max(e["net_ratio"], 1e-3))) + 2 * e["disc"]
            rows.append({"method": kind, "seed": sd, **{k: e[k] for k in ("G1", "G3", "net_ratio", "disc")}, **jc, "score": score})
        v9.rollout = orig
    return rows


def main(step):
    from bench.sim import CYC
    df = load_df()
    sets = make_sets(df)
    res = v4.stream_res()
    thr = J.jump_thr()
    model = v9.load9(2000)
    names = {"dev": ["dev_A", "dev_B", "dev_ours"], "v7": ["dev_ours"], "final": ["final"]}[step]
    kinds = ("v7",) if step == "v7" else ("v10", "v5", "v6")
    if step == "final":
        dv = pd.read_csv(OUT / "compare_dev.csv")
        best = dv.groupby("method")["score"].mean().idxmin()
        kinds = ("v10", best) if best != "v10" else ("v10",)
        v7 = pd.read_csv(OUT / "compare_v7.csv")
        if v7["score"].mean() < dv[(dv["set"] == "dev_ours") & (dv["method"] == "v10")]["score"].mean():
            kinds = kinds + ("v7",)
        print("선택된 방법:", best, "| final 비교:", kinds, flush=True)
    out = []
    for name in names:
        S = build_starts(df, sets, name, res, thr, CYC)
        if len({x["stream"] for x in S}) < 2:                         # 흐름이 하나뿐이면 구분 점수 교차검증을 세션 단위로 묶음 (final 실행 전 수정)
            for x in S:
                x["stream_full"], x["stream"] = x["stream"], f'{x["stream"]}#{x["session"]}'
            orig_res = res
            res = {**res, **{x["stream"]: orig_res[x["stream_full"]] for x in S}}
        ref = df[df.set_index(["stream", "session"]).index.isin(list(zip(sets.loc[sets["set"] == name, "stream"], sets.loc[sets["set"] == name, "session"])))]
        dd = ref.groupby(["stream", "session"])[v9.ZC].diff().abs().to_numpy(); dd[dd >= 50] = np.nan
        dthr = np.nanquantile(dd, 0.999, axis=0)                       # 그 표본의 실측 99.9% (지표 정의는 v9.evaluate와 같은 방식)
        print(f"{name}: 세션 {len(S)}개", flush=True)
        for r in evaluate_set(S, model, dthr, CYC, kinds, thr):
            out.append({"set": name, **r}); print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in out[-1].items()}, flush=True)
    t = pd.DataFrame(out)
    t.to_csv(OUT / f"compare_{step}.csv", index=False)
    pd.set_option("display.width", 250)
    agg = t.groupby(["set", "method"])[["G1", "jump_count_ratio", "jcr_5%", "jcr_95%", "net_ratio", "disc", "score"]].mean().round(3)
    print(agg.to_string())
    if step == "dev":
        print("방법별 dev 점수 평균:", t.groupby("method")["score"].mean().round(3).to_dict())


if __name__ == "__main__":
    import world.v10  # noqa: F401
    main(sys.argv[1] if len(sys.argv) > 1 else "dev")
