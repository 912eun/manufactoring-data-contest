"""설비 이력 기반 급변 사건 + 월드 모델 v10 평상시 흐름 (반모수 하이브리드). python -m world.jumps

문제 (2026-10-07): v10 반분 판정에서 급변 빈도가 설비마다 0.11~2.2배. v11(이력 요약을 입력에 추가)도 0.19로 실패.
  → 급변은 몇백~몇천 샷에 한 번이라 문맥 32샷·요약 입력으로 신경망이 설비별 빈도를 따르지 못함.
설계 (결과 보기 전 고정; 근거: 레짐 전환 모델 rSLDS·RED-SDS의 평상시/사건 분리, 사건은 설비 과거 기록으로 직접 추정)
  급변 정의 : 세션 안 사이클 변수 중 하나라도 |Δz| > 학습 흐름 변수별 99.9% 분위수 (world.v11.jump_thr와 같음)
  평상시    : world.v10(iter 2000) 생성. 사이클 변수의 한 걸음 변화를 그 임계의 0.99배로 잘라 신경망 자체 급변을 없앰
  급변 빈도 : 그 흐름에서 세션 시작 직전 5,000샷(과거만)의 급변 샷 비율 λ. 500샷 미만이면 학습 흐름 전체의 급변 비율
  급변 모양 : 같은 과거 이력의 급변 사건에서 무작위 추출. 사건 = 급변 샷의 Δz 벡터(24변수)와 '튐/계단' 구분
              (튐: 다음 샷이 급변 전 값으로 돌아옴 — 다음 샷 |z − 직전 값| < 급변 크기의 절반인 변수가 과반). 과거 사건이 5개 미만이면 학습 흐름 전체에서
  적용      : 생성 샷마다 확률 λ로 사건. 계단이면 그 뒤 생성값 전체에 Δz를 더하고(세션 기준값도 이동), 튐이면 그 샷에만 더함
  판정      : v10.split_select와 같은 반분(seed 42)의 A·B 절반 각각 — 조정할 파라미터가 없어 둘 다 독립 판정. 기준은 v9.evaluate와 같음
수정 v2 (첫 결과 확인 후, 2026-10-07): B 절반 급변 0.10 → 1.27로 맞았지만 계단 누적으로 순변화 5.9배(A 95배), 대체 빈도(전체 평균 0.59%)가 높음
  → 사건 = 급변 후 '돌아올 때까지(최대 20샷)의 실제 편차 궤적'을 그대로 재생, 20샷 안에 안 돌아오면 그 뒤 편차 유지(계단)
  → 대체 빈도 = 학습 흐름별 급변 비율의 중앙값
  A·B 절반은 결과를 본 뒤라 독립이 아님 → 추가 독립 판정: CN7·RG3 대회 제공 기간(~10/20) 세션 (같은 공장, 모델 학습·조정에 미사용)
수정 v3 (v2 결과 확인 후): 급변 임계를 학습 흐름 전체 기준으로 잡아, 조용한 흐름(CN7·RG3)에서는 잘린 신경망 움직임도 그 흐름 기준으론 급변(8.5배).
  → 흐름별 임계 thr_s = 그 흐름 직전 5,000샷의 변수별 |Δz| 99.9% 분위수. 신경망 움직임은 0.99·thr_s로 자르고, 급변 = 과거에서 thr_s를 넘은 실제 사건을
    그 비율로 재생 (경험적 꼬리 대체). 이력 500샷 미만이면 학습 흐름 임계·사건·비율 중앙값
  A·B·CN7·RG3 대회 기간은 결과를 본 개발용. 마지막 독립 확인 = CN7 외삽 기간 세션(10/27~, 이 작업에서 처음 사용)
수정 v4 (v3 결과 확인 후): 급변 사건 재생만으로는 '중간 크기 움직임' 분포의 흐름별 차이를 못 고침 (v3: 급변 2.3~4.8배, 순변화 최대 6.9배)
  → 분위수 대응(quantile mapping, 기후 모델 편향 보정: Maraun 2016, Cannon et al. 2015): 생성된 한 걸음 변화의 크기 |Δ|만 변수별로
    그 흐름 직전 5,000샷(세션 안)의 |Δ| 경험 분포에 순위 대응. 부호·순서(시간 구조)는 신경망 그대로. 사건 재생은 쓰지 않음.
    이력 500샷 미만이면 v10 그대로
v4 결과: 순변화 32~46배로 악화(크기만 바꾸면 '오르고 같은 크기로 돌아오는' 짝이 깨짐) → 폐기.
진단: 건수 기준으로 보면 A 절반은 0.65 (세션 부트스트랩 90% 0.27~1.20)로 불확실성 안, B 절반만 0.14 (0.05~0.30)로 부족.
수정 v5 (v2 기반, 결과 보기 전 고정): (1) 이력 500샷 미만 세션은 대체 빈도를 쓰지 않고 v10 그대로 (2) 사건은 실제 편차 궤적을 최대 20샷만 재생,
  영구 계단 없음. 임계·자르기는 v2와 같음(학습 흐름 임계). 판정에 건수 기준 급변 비율 + 세션 부트스트랩 90% 추가.
  마지막 독립 확인 = CN7 외삽 (--final)
결과: outputs/world/jumps/split_v5.csv, final_v5.csv
"""
import numpy as np
import pandas as pd

from . import v4, v8
from . import v10  # noqa: F401  (v9를 v10 설정으로)
from . import v9
from .model import D, OUT as WOUT

OUT = WOUT / "jumps"
HIST, MINH, MINJ = 5000, 500, 5
CYCI = None


RET = 20


def events_from(z, m, sess, thr, cyc):
    """시간순 z → (급변 샷 표시, 사건 목록[편차 궤적 (k, 24)]). 편차 = z_{t+j} − z_{t−1}, 돌아오면(급변 변수 과반이 |편차| < 급변 크기/2) 거기서 끝,
    RET샷 안에 안 돌아오면 RET샷 궤적 (마지막 편차가 유지되는 계단으로 사용)."""
    dz = np.diff(z, axis=0, prepend=z[:1])
    new = np.r_[True, sess[1:] != sess[:-1]]
    big = (np.abs(dz[:, cyc]) > thr[cyc]) & m[:, cyc] & ~new[:, None]
    J = big.any(1)
    ev = []
    for t in np.where(J)[0]:
        base = z[t - 1]
        cols = np.array(cyc)[big[t]]
        traj = []
        for j in range(RET):
            if t + j >= len(z) or sess[t + j] != sess[t]:
                break
            dev = np.where(m[t + j], z[t + j] - base, 0)
            if j > 0 and (np.abs(dev[cols]) < np.abs(dz[t, cols]) / 2).mean() > 0.5:
                break
            traj.append(dev)
        ev.append(np.array(traj, np.float32))
    return J, ev


def jump_thr():
    """학습 흐름의 변수별 |Δz| 99.9% 분위수 (world.v11.jump_thr와 같은 계산; v11을 import하면 v9 설정이 바뀌어 복사)."""
    df = pd.read_parquet(WOUT / "shots.parquet", columns=["stream", "session", "split"] + v9.ZC)
    tr = df[(df["split"] == "train") & ~df["stream"].str.startswith("OURS")]
    d = tr.groupby(["stream", "session"])[v9.ZC].diff().abs().to_numpy(); d[d >= 50] = np.nan
    return np.nanquantile(d, 0.999, axis=0).astype(np.float32)


class Pool:
    """학습 흐름 전체의 급변 비율과 사건 (이력 부족 시 대체)."""

    def __init__(self, thr, cyc):
        df = pd.read_parquet(WOUT / "shots.parquet", columns=["stream", "session", "split"] + v9.ZC)
        tr = df[(df["split"] == "train") & ~df["stream"].str.startswith("OURS")]
        rates, evs = [], []
        for _, g in tr.groupby("stream", sort=False):
            z = g[v9.ZC].to_numpy(np.float32); m = ~np.isnan(z)
            J, ev = events_from(np.nan_to_num(z), m, g["session"].to_numpy(), thr, cyc)
            rates.append(J.mean()); evs += ev
        self.rate = float(np.median(rates)); self.events = evs


def history_moves(stream_df, session):
    """그 흐름 직전 HIST샷의 세션 안 |Δz| (변수별 표본). 부족하면 None."""
    z = stream_df[v9.ZC].to_numpy(np.float32); m = ~np.isnan(z); sess = stream_df["session"].to_numpy()
    i0 = np.where(sess == session)[0][0]
    lo = max(0, i0 - HIST)
    if i0 - lo < MINH:
        return None
    zz, mm, ss = np.nan_to_num(z[lo:i0]), m[lo:i0], sess[lo:i0]
    dz = np.abs(np.diff(zz, axis=0)); ok = (ss[1:] == ss[:-1])[:, None] & mm[1:] & mm[:-1]
    return [dz[ok[:, j], j] for j in range(D)]


def _qmap(orig, model, s, n, rng):
    z = orig(model, s, n, rng)
    H = s.get("hmoves")
    if H is None:
        return z
    C = v9.CTX
    gen = z[C - 1:].copy()
    d = np.diff(gen, axis=0)
    for j in range(D):
        if not s["m"][C - 1, j] or len(H[j]) < 50:
            continue
        a = np.abs(d[:, j])
        rk = (np.argsort(np.argsort(a + rng.random(len(a)) * 1e-9)) + 0.5) / len(a)   # 동률은 무작위로 풀어 순위
        d[:, j] = np.sign(d[:, j]) * np.quantile(H[j], rk)
    gen = np.vstack([gen[:1], gen[:1] + np.cumsum(d, 0)])
    z[C - 1:] = gen
    return z


def history_v5(stream_df, session, thr, cyc):
    """v5: 학습 흐름 임계로 과거 급변 비율·궤적. 이력 부족이거나 사건 5개 미만이면 None (v10 그대로)."""
    z = stream_df[v9.ZC].to_numpy(np.float32); m = ~np.isnan(z); sess = stream_df["session"].to_numpy()
    i0 = np.where(sess == session)[0][0]
    lo = max(0, i0 - HIST)
    if i0 - lo < MINH:
        return None
    J, ev = events_from(np.nan_to_num(z[lo:i0]), m[lo:i0], sess[lo:i0], thr, cyc)
    return (float(J.mean()), ev) if len(ev) >= MINJ else (float(J.mean()), None)


def _v5(orig, model, s, n, rng, thr, cyc):
    z = orig(model, s, n, rng)
    if s.get("jh") is None:
        return z
    rate, ev = s["jh"]
    C = v9.CTX
    gen = z[C - 1:].copy()
    d = np.diff(gen, axis=0)
    cap = thr * 0.99
    d[:, cyc] = np.clip(d[:, cyc], -cap[cyc], cap[cyc])
    gen = np.vstack([gen[:1], gen[:1] + np.cumsum(d, 0)])
    if ev:
        msk = s["m"][C - 1]
        for t in np.where(rng.random(n) < rate)[0]:
            tr_ = np.where(msk, ev[rng.integers(len(ev))], 0)
            k = min(len(tr_), n - t)
            gen[t + 1:t + 1 + k] += tr_[:k]                            # 최대 20샷 재생, 영구 계단 없음
    z[C - 1:] = gen
    return z


def jump_counts(S, model, rng, dthr, cyc, reps=3):
    """건수 기준 급변 비율과 세션 부트스트랩 90%."""
    rj, gj = [], []
    for s in S:
        n = len(s["z"]) - v9.CTX
        rj.append(((np.abs(np.diff(s["z"][v9.CTX - 1:, cyc], axis=0)) > dthr[cyc]) & s["m"][v9.CTX:][:, cyc]).any(1).sum())
        g = 0.0
        for _ in range(reps):
            z = v9.rollout(model, s, n, rng); z = np.round(z / s["r"]) * s["r"]
            g += ((np.abs(np.diff(z[v9.CTX - 1:, cyc], axis=0)) > dthr[cyc]) & s["m"][v9.CTX - 1, cyc]).any(1).sum() / reps
        gj.append(g)
    rj, gj = np.array(rj, float), np.array(gj)
    bs = [gj[i].sum() / max(rj[i].sum(), 0.5) for i in (rng.integers(len(rj), size=len(rj)) for _ in range(2000))]
    return {"real_jumps": int(rj.sum()), "sim_jumps": round(float(gj.sum()), 1), "jump_count_ratio": float(gj.sum() / max(rj.sum(), 0.5)),
            "jcr_5%": float(np.percentile(bs, 5)), "jcr_95%": float(np.percentile(bs, 95))}


def history(stream_df, session, thr, cyc, pool):
    """반환: (급변 비율, 사건 목록, 출처, 흐름별 임계)."""
    z = stream_df[v9.ZC].to_numpy(np.float32); m = ~np.isnan(z); sess = stream_df["session"].to_numpy()
    i0 = np.where(sess == session)[0][0]
    lo = max(0, i0 - HIST)
    if i0 - lo < MINH:
        return pool.rate, pool.events, "pool", thr
    zz, mm, ss = np.nan_to_num(z[lo:i0]), m[lo:i0], sess[lo:i0]
    dz = np.abs(np.diff(zz, axis=0)); same = ss[1:] == ss[:-1]
    dz = np.where(mm[1:] & same[:, None], dz, np.nan); dz[dz >= 50] = np.nan
    thr_s = np.nan_to_num(np.nanquantile(dz, 0.999, axis=0), nan=float(np.nanmedian(thr))).astype(np.float32)
    thr_s = np.maximum(thr_s, 1e-3)
    J, ev = events_from(zz, mm, ss, thr_s, cyc)
    rate = float(J.mean())
    return rate, (ev if len(ev) >= MINJ else pool.events), ("own" if len(ev) >= MINJ else "own-rate/pool-shape"), thr_s


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    from bench.sim import CYC
    thr = jump_thr()
    pool = None
    print("v5: 과거 급변 궤적 재생 (이력 있을 때만, 최대 20샷)", flush=True)
    rng = np.random.default_rng(v9.SEED)
    df = pd.read_parquet(WOUT / "shots.parquet", columns=["stream", "session", "split", "gap_s"] + v9.ZC)
    va = df[df["split"] == "val"]
    d = va.groupby(["stream", "session"])[v9.ZC].diff().abs().to_numpy(); d[d >= 50] = np.nan
    dthr = np.nanquantile(d, 0.999, axis=0)
    streams = sorted(va["stream"].unique())
    A = set(rng.choice(streams, len(streams) // 2, replace=False))   # v10.split_select와 같은 반분
    res = v4.stream_res()
    model = v9.load9(2000)
    rows = []
    import sys as _s
    for half, keep in ((() if "--final" in _s.argv else (("A", lambda x: x in A), ("B", lambda x: x not in A)))):
        sub = va[va["stream"].map(keep)]
        S = []
        for (st, ss), g in sub.groupby(["stream", "session"], sort=False):
            if len(g) >= 92:
                g = g.iloc[:32 + 300]
                zz = g[v9.ZC].to_numpy(np.float32)
                S.append({"stream": st, "session": ss, "z": np.nan_to_num(zz), "m": ~np.isnan(zz),
                          "gap": np.log1p(np.nan_to_num(g["gap_s"].to_numpy(np.float32), nan=0).clip(0, 1800)) / 7, "r": res[st]})
        S = [S[i] for i in rng.choice(len(S), min(40, len(S)), replace=False)]
        src = []
        for s in S:
            s["jh"] = history_v5(va[va["stream"] == s["stream"]], s["session"], thr, CYC)
            src.append("v10" if s["jh"] is None else ("own" if s["jh"][1] else "rate-only→v10"))
        orig = v9.rollout
        # 하이브리드로 평가 (v9.evaluate가 쓰는 rollout을 잠시 교체)
        v9.rollout = lambda mdl, s_, n_, r_, _o=orig: _v5(_o, mdl, s_, n_, r_, thr, CYC)
        r = {"half": half, **v9.evaluate(S, model, rng, dthr), **jump_counts(S, model, rng, dthr, CYC), "history_source": pd.Series(src).value_counts().to_dict()}
        v9.rollout = orig
        base = {"half": half + " (v10 단독)", **v9.evaluate(S, model, rng, dthr), **jump_counts(S, model, rng, dthr, CYC)}
        rows += [base, r]
        print(base, flush=True); print(r, flush=True)
    # 추가 독립 판정: CN7·RG3 대회 제공 기간 세션
    ours = df[df["stream"].str.startswith("OURS")].copy()
    ts = pd.read_parquet(WOUT / "shots.parquet", columns=["ts"]).loc[ours.index, "ts"]
    import sys
    FINAL = "--final" in sys.argv                                       # 마지막 독립 확인: CN7 외삽 기간
    if FINAL:
        rows = []
        ours = ours[(ts >= "2020-10-27") & ours["stream"].eq("OURS / CN7")]
        hist_df = df[df["stream"].eq("OURS / CN7")]
    else:
        ours = ours[ts < "2020-10-21"]
        hist_df = None
    dO = ours.groupby(["stream", "session"])[v9.ZC].diff().abs().to_numpy(); dO[dO >= 50] = np.nan
    dthrO = np.nanquantile(dO, 0.999, axis=0)
    S = []
    for (st, ss), g in ours.groupby(["stream", "session"], sort=False):
        if len(g) >= 92:
            g = g.iloc[:32 + 300]
            zz = g[v9.ZC].to_numpy(np.float32)
            S.append({"stream": st, "session": ss, "z": np.nan_to_num(zz), "m": ~np.isnan(zz),
                      "gap": np.log1p(np.nan_to_num(g["gap_s"].to_numpy(np.float32), nan=0).clip(0, 1800)) / 7, "r": res[st]})
    src = []
    for s in S:
        s["jh"] = history_v5((hist_df if hist_df is not None else ours[ours["stream"] == s["stream"]]), s["session"], thr, CYC)
        src.append("v10" if s["jh"] is None else ("own" if s["jh"][1] else "rate-only→v10"))
    orig = v9.rollout
    tag = "CN7 외삽 (마지막 독립)" if FINAL else "CN7·RG3 대회 기간"
    base = {"half": f"{tag} (v10 단독)", **v9.evaluate(S, model, rng, dthrO), **jump_counts(S, model, rng, dthrO, CYC)}
    v9.rollout = lambda mdl, s_, n_, r_, _o=orig: _v5(_o, mdl, s_, n_, r_, thr, CYC)
    r = {"half": f"{tag} (하이브리드 v5)", **v9.evaluate(S, model, rng, dthrO), **jump_counts(S, model, rng, dthrO, CYC), "history_source": pd.Series(src).value_counts().to_dict()}
    v9.rollout = orig
    rows += [base, r]; print(base, flush=True); print(r, flush=True)
    pd.DataFrame(rows).to_csv(OUT / ("final_v5.csv" if FINAL else "split_v5.csv"), index=False)


def _hyb(orig, model, s, n, rng, thr, cyc):
    z = orig(model, s, n, rng)
    C = v9.CTX
    gen = z[C - 1:].copy()
    d = np.diff(gen, axis=0)
    cap = s.get("thr_s", thr) * 0.99
    d[:, cyc] = np.clip(d[:, cyc], -cap[cyc], cap[cyc])
    gen = np.vstack([gen[:1], gen[:1] + np.cumsum(d, 0)])
    msk = s["m"][C - 1]
    for t in np.where(rng.random(n) < s["jrate"])[0]:
        tr_ = s["jevents"][rng.integers(len(s["jevents"]))]
        tr_ = np.where(msk, tr_, 0)
        k = min(len(tr_), n - t)
        gen[t + 1:t + 1 + k] += tr_[:k]
        if len(tr_) == RET:                                            # 안 돌아온 사건 = 계단
            gen[t + 1 + k:] += tr_[-1]
    z[C - 1:] = gen
    return z


if __name__ == "__main__":
    main()
