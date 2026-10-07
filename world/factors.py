"""외부·운영 요소 검정: 공정값 밖의 요소가 '급변'에 대한 정보를 더하는가. python -m world.factors [build|t1|t2|t3]

요소 (2026-10-04, 결과 보기 전 고정)
  W 기상 : 이슬점, 상대습도, 외기온도 (Open-Meteo 재분석, 울산 35.54N 129.31E, 시간 단위)
           공장 위치는 가이드북에 없음. 울산 가정 근거: 수행기관 UNIST, 같은 변수명을 쓴 Jung et al. 2021의 '울산 사출 업체'
  T 시각 : 시(sin, cos), 주말 여부
  S 운영 : 세션 시작 후 경과(분, log1p), 세션 직전 정지 길이(분, log1p)
  모두 학습 분할 기준으로 표준화
T1 월드 모델: 기본 모델(seed 42, 43)과 요소 추가 모델(W, T, S, 전체)을 같은 절차로 학습(≤1,000회, 200회마다 체크포인트,
   검증 평균 NLL 최소 선택). 검증 흐름에서 (1) 평균 NLL/변수, (2) 급변 예측 AUC
   (모델 예측분포로 계산한 '다음 샷 급변 확률' vs 실제 급변, 급변 = 변수별 |Δz| > 실제 검증 99.9%)
   판정: NLL 개선 > 기본 모델 두 시드 차이, 그리고 AUC 개선의 세션 단위 부트스트랩 95% 구간 > 0
T2 다른 제품 로트 ERR: 로트 평균 이슬점·습도·기온·시각 vs ERR/샷, 제품 내 Spearman 평균.
   판정: 제품 내 순열 p < 0.05, 그리고 날짜 순서를 뺀 부분 상관도 p < 0.05
T3 우리 불량: CN7·RG3 라벨 날짜별 불량 유무와 이슬점 (기술 통계만)
결과: outputs/world/{factors.parquet, factor_t1.csv, factor_t2.csv, factor_t3.csv}
"""
import sys

import numpy as np
import pandas as pd
import torch
from scipy.stats import norm, rankdata, spearmanr

from src.config import FEATS, SEED, data_file
from .explore import CYC
from .model import D, OUT, WorldModel, load_sessions, mixture_nll, train

GROUPS = {"W": ["dew", "rh", "temp"], "T": ["hour_sin", "hour_cos", "weekend"], "S": ["since_start", "idle_before"],
          "O": ["since_order"]}   # O (v3): 생산지시 교체 후 경과 샷 수 (log1p). 급변의 42%가 교체 직후 50샷에 몰림 (factors2)
ALL = sum(GROUPS.values(), [])


def build():
    df = pd.read_parquet(OUT / "shots.parquet", columns=["stream", "session", "split", "ts", "gap_s", "lot"])
    w = pd.read_csv(data_file("external/weather/ulsan_2020_hourly.csv"), parse_dates=["time"]).set_index("time")
    hr = df["ts"].dt.floor("h")
    f = pd.DataFrame(index=df.index)
    f["dew"], f["rh"], f["temp"] = (w.reindex(hr)[c].to_numpy() for c in ("dew_point_2m", "relative_humidity_2m", "temperature_2m"))
    h = df["ts"].dt.hour + df["ts"].dt.minute / 60
    f["hour_sin"], f["hour_cos"] = np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24)
    f["weekend"] = (df["ts"].dt.dayofweek >= 5).astype(float)
    t0 = df.groupby(["stream", "session"])["ts"].transform("min")
    f["since_start"] = np.log1p((df["ts"] - t0).dt.total_seconds() / 60)
    first_gap = df["gap_s"].where(df.groupby(["stream", "session"]).cumcount() == 0)
    f["idle_before"] = np.log1p(first_gap.groupby([df["stream"], df["session"]]).transform("first").fillna(0) / 60)
    new_order = df.groupby("stream")["lot"].transform(lambda x: x.ne(x.shift()))
    f["since_order"] = np.log1p(df.assign(k=new_order.astype(int)).groupby("stream")["k"].cumsum().pipe(
        lambda c: df.groupby([df["stream"], c]).cumcount()))
    tr = df["split"] == "train"
    for c in ALL:
        f[c] = (f[c] - f.loc[tr, c].mean()) / (f.loc[tr, c].std() + 1e-9)
    f.to_parquet(OUT / "factors.parquet", index=False)
    print(f.describe().round(2).T[["mean", "std", "min", "max"]].to_string(), f"\n기상 결측 {f['dew'].isna().mean():.2%}")


def _best(tag, extra):
    out = OUT / "variants" / tag
    log = pd.read_csv(out / "train_log.csv")
    it = int(log.loc[log["val_nll_var"].idxmin(), "iter"])
    m = WorldModel(len(extra or [])); m.load_state_dict(torch.load(out / "ckpt" / f"iter_{it}.pt", weights_only=False, map_location="cpu")["model"]); m.eval()
    return m, it, float(log["val_nll_var"].min())


@torch.no_grad()
def jump_scores(model, seqs, dthr):
    """세션별 [예측 급변 확률, 실제 급변] (첫 샷 제외)."""
    out = []
    thr = torch.tensor(dthr[CYC])
    for x, z, m in seqs:
        logit, mu, ls, _ = model(torch.tensor(x[None, :-1]))
        prev = torch.tensor(z[None, :-1, CYC]).unsqueeze(-2)
        mk = torch.tensor(m[None, 1:, CYC] & m[None, :-1, CYC]).unsqueeze(-2)
        muc, sdc = mu[..., CYC], ls[..., CYC].exp()
        p_in = torch.tensor(norm.cdf(((prev + thr - muc) / sdc).numpy()) - norm.cdf(((prev - thr - muc) / sdc).numpy()))
        p_in = torch.where(mk, p_in.clamp(1e-12, 1), torch.ones_like(p_in))
        p_nojump = (torch.softmax(logit, -1) * p_in.prod(-1)).sum(-1)[0].numpy()
        actual = ((np.abs(np.diff(z[:, CYC], axis=0)) > dthr[CYC]) & m[1:, CYC] & m[:-1, CYC]).any(1)
        out.append((1 - p_nojump, actual))
    return out


def _auc(parts):
    s = np.concatenate([p for p, _ in parts]); y = np.concatenate([a for _, a in parts])
    if y.sum() == 0 or y.all():
        return np.nan
    r = rankdata(s)
    return (r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum())


def t1():
    from .explore import best_model, calib
    _, dthr, _ = calib(best_model())
    variants = {"base_s42": (None, 42), "base_s43": (None, 43), "W": (GROUPS["W"], 42), "T": (GROUPS["T"], 42),
                "S": (GROUPS["S"], 42), "ALL": (ALL, 42)}
    for tag, (extra, seed) in variants.items():
        if not (OUT / "variants" / tag / "train_log.csv").exists():
            train(iters=1000, extra=extra, tag=tag, seed=seed)
    rng = np.random.default_rng(SEED)
    res, parts = [], {}
    for tag, (extra, _) in variants.items():
        m, it, nll = _best(tag, extra)
        parts[tag] = jump_scores(m, load_sessions("val", extra), dthr)
        res.append({"variant": tag, "best_iter": it, "val_nll_var": nll, "jump_auc": _auc(parts[tag]),
                    "jumps": int(sum(a.sum() for _, a in parts[tag]))})
    t = pd.DataFrame(res).set_index("variant")
    seed_gap = abs(t.loc["base_s42", "val_nll_var"] - t.loc["base_s43", "val_nll_var"])
    base = parts["base_s42"]
    for tag in ("W", "T", "S", "ALL"):
        diffs = []
        for _ in range(500):
            idx = rng.integers(len(base), size=len(base))
            diffs.append(_auc([parts[tag][i] for i in idx]) - _auc([base[i] for i in idx]))
        lo, hi = np.nanpercentile(diffs, [2.5, 97.5])
        t.loc[tag, "auc_diff_CI"] = f"{lo:+.3f}~{hi:+.3f}"
        t.loc[tag, "nll_gain"] = t.loc["base_s42", "val_nll_var"] - t.loc[tag, "val_nll_var"]
        t.loc[tag, "verdict"] = "정보 있음" if (t.loc[tag, "nll_gain"] > seed_gap and lo > 0) else "정보 없음"
    t.to_csv(OUT / "factor_t1.csv")
    print(f"기본 모델 시드 간 NLL 차이 = {seed_gap:.4f}")
    print(t.round(4).to_string())


def t2():
    sh = pd.read_parquet(OUT / "shots.parquet", columns=["stream", "product", "ts", "lot", "err"])
    f = pd.read_parquet(OUT / "factors.parquet", columns=["dew", "rh", "temp", "hour_sin", "hour_cos"])
    d = pd.concat([sh, f], axis=1)
    d = d[~d["stream"].str.startswith("OURS") & d["err"].notna()]
    L = d.groupby(["product", "lot"]).agg(n=("err", "size"), err=("err", "first"), t=("ts", "median"),
                                           dew=("dew", "mean"), rh=("rh", "mean"), temp=("temp", "mean"), hs=("hour_sin", "mean")).reset_index()
    L = L[L["n"] >= 50]
    L["rate"], L["t_rank"] = L["err"] / L["n"], L["t"].astype("int64")
    rng = np.random.default_rng(SEED)

    def within(df, x, partial=False):
        def one(g):
            if len(g) < 5 or g[x].nunique() < 2 or g["rate"].nunique() < 2:
                return np.nan
            if not partial:
                return spearmanr(g[x], g["rate"]).statistic
            rx, ry, rt = (rankdata(g[c]) for c in (x, "rate", "t_rank"))
            ex = rx - np.polyval(np.polyfit(rt, rx, 1), rt); ey = ry - np.polyval(np.polyfit(rt, ry, 1), rt)
            return np.corrcoef(ex, ey)[0, 1]
        r = df.groupby("product").apply(one)
        return np.nanmean(r), int(r.notna().sum())

    rows = []
    for x in ("dew", "rh", "temp", "hs"):
        for partial in (False, True):
            obs, n = within(L, x, partial)
            null = [within(L.assign(rate=L.groupby("product")["rate"].transform(lambda s: rng.permutation(s.to_numpy()))), x, partial)[0] for _ in range(300)]
            p = (1 + np.sum(np.abs(null) >= abs(obs))) / 301
            rows.append({"factor": x, "time_trend_removed": partial, "products": n, "lots": len(L), "mean_rho": obs, "perm_p(양측)": p})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "factor_t2.csv", index=False)
    print(t.round(3).to_string(index=False))


def t3():
    sh = pd.read_parquet(OUT / "shots.parquet", columns=["stream", "ts", "y", "reason"])
    f = pd.read_parquet(OUT / "factors.parquet", columns=["dew", "rh"])
    w = pd.read_csv(data_file("external/weather/ulsan_2020_hourly.csv"), parse_dates=["time"]).set_index("time")
    d = sh[sh["y"].notna()].copy()
    d["dew_c"] = w.reindex(d["ts"].dt.floor("h"))["dew_point_2m"].to_numpy()
    d["rh_pct"] = w.reindex(d["ts"].dt.floor("h"))["relative_humidity_2m"].to_numpy()
    d["date"] = d["ts"].dt.date
    t = d.groupby(["stream", "date"]).agg(shots=("y", "size"), bad=("y", "sum"), gas=("reason", lambda r: r.fillna("").str.contains("가스").sum()),
                                          dew_c=("dew_c", "mean"), rh_pct=("rh_pct", "mean")).reset_index()
    t.to_csv(OUT / "factor_t3.csv", index=False)
    print(t.round(1).to_string(index=False))


if __name__ == "__main__":
    {"build": build, "t1": t1, "t2": t2, "t3": t3}[sys.argv[1] if len(sys.argv) > 1 else "build"]()
