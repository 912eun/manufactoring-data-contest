"""시뮬레이터를 파이프라인 시험장으로 쓰기. python -m world.pipeline_sim [risk|inject|plan|all]

설정 (2026-10-04, 결과 보기 전 고정)
  A. 기상 시뮬레이터: 기상 추가 월드 모델 W (seed 42, 검증 NLL 최소 체크포인트). 입력 기상은 시작 세션의 실제 시간별 값을
     이어서 쓰고, 세션이 끝나면 마지막 값 유지
  B. 로트 위험 모듈: 다른 제품 로트(≥50샷)에서 Poisson 회귀  불량 수 ~ 제품 + 상대습도(z) [+ 제품 내 시간 순위], offset log(샷 수)
     습도 1 표준편차당 상대위험 RR, 로트 부트스트랩 500회 95% 구간. 구간이 1을 넘으면 사용
  1. 고장 주입: CN7·RG3 학습 구간(10/16 이전) 세션(≥64샷)의 앞 32샷에서 시작해 300샷 생성(시작점마다 10회)
     → 10/16 미성형 급변 패턴(그 3샷 z − 직전 30샷 중앙값, 사이클 변수)을 ×0.25/0.5/1/2 크기, 1~3샷 길이로
     50~250번째 샷 중 무작위 위치에 주입 (주입 뒤에는 원래 흐름으로 복귀)
     검출기: (i) 월드 모델 놀람(NLL/변수, 모델 W로 계산) (ii) 세션 적응형 급변 점수(사이클 변수 |z − 직전 30샷 중앙값| / max(MAD, 0.67) 최대)
     임계: 주입 없는 시뮬레이션 샷(33번째 이후)의 99% 분위수 = 오경보 1%
     보고: 주입 시작부터 0/2/5샷 안 검출률. '감도'이며 실제 Recall이 아님
  2. 계획: (a) 1의 임계를 실제 CN7·RG3 10/16 이후 양품·미라벨 샷에 적용한 실제 오경보율 (판정: 0.5~2%)
           (b) 날짜별 검사량 = 경보 + 생산지시 교체 후 50샷 + 무작위 2% × 습도 상대위험(B)
결과: outputs/world/pipeline_{risk,inject,calib,plan}.csv
"""
import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm
import torch

from src.config import FEATS, SEED, data_file
from .explore import CYC
from .factors import GROUPS, _best
from .model import D, OUT, load_sessions, mixture_nll

ZC = [f"z_{c}" for c in FEATS]
WX = GROUPS["W"]
SCALES, LENS, REPS, HIST, HOR = (0.25, 0.5, 1.0, 2.0), (1, 2, 3), 10, 32, 300
MAD_FLOOR = 0.67


# ---------------------------------------------------------------- B. 로트 위험 모듈
def lot_risk(rng):
    sh = pd.read_parquet(OUT / "shots.parquet", columns=["stream", "product", "ts", "lot", "err"])
    f = pd.read_parquet(OUT / "factors.parquet", columns=["rh"])
    d = pd.concat([sh, f], axis=1)
    d = d[~d["stream"].str.startswith("OURS") & d["err"].notna()]
    L = d.groupby(["product", "lot"]).agg(n=("err", "size"), err=("err", "first"), rh=("rh", "mean"), t=("ts", "median")).reset_index()
    L = L[L["n"] >= 50].reset_index(drop=True)
    L["err"] = L["err"].clip(upper=L["n"])
    L["t_rank"] = L.groupby("product")["t"].rank(pct=True) - 0.5

    def fit(df, trend):
        X = pd.get_dummies(df["product"], drop_first=True, dtype=float)
        X["rh"] = df["rh"]
        if trend:
            X["t_rank"] = df["t_rank"]
        X = sm.add_constant(X)
        r = sm.GLM(df["err"], X, family=sm.families.Poisson(), offset=np.log(df["n"])).fit()
        return float(np.exp(r.params["rh"])), float(r.pearson_chi2 / r.df_resid)

    rows = []
    for trend in (False, True):
        rr, disp = fit(L, trend)
        boot = []
        for _ in range(500):
            idx = rng.integers(len(L), size=len(L))
            try:
                boot.append(fit(L.iloc[idx].reset_index(drop=True), trend)[0])
            except Exception:
                pass
        lo, hi = np.percentile(boot, [2.5, 97.5])
        rows.append({"model": "제품 + 습도" + (" + 시간 순위" if trend else ""), "lots": len(L), "products": L["product"].nunique(),
                     "RR_per_1SD_rh": rr, "CI95": f"{lo:.3f}~{hi:.3f}", "overdispersion": disp, "use": lo > 1})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "pipeline_risk.csv", index=False)
    print("[B] 로트 위험 모듈 (습도 1 표준편차당 불량 상대위험)"); print(t.round(3).to_string(index=False))
    return float(t.loc[1, "RR_per_1SD_rh"]) if bool(t.loc[1, "use"]) else 1.0


# ---------------------------------------------------------------- 시뮬레이션 도구
def our_start_sessions():
    """CN7·RG3 학습 구간 세션 (≥64샷) + 그 세션 뒤로 이어지는 실제 기상."""
    df = pd.read_parquet(OUT / "shots.parquet", columns=["stream", "session", "split", "ts", "gap_s"] + ZC)
    f = pd.read_parquet(OUT / "factors.parquet", columns=WX)
    df = pd.concat([df, f], axis=1)
    df = df[df["stream"].str.startswith("OURS") & (df["split"] == "train")]
    out = []
    for (st, ss), g in df.groupby(["stream", "session"], sort=False):
        if len(g) < 64:
            continue
        z = g[ZC].to_numpy(np.float32); m = ~np.isnan(z)
        gap = np.log1p(np.nan_to_num(g["gap_s"].to_numpy(np.float32), nan=0).clip(0, 1800)) / 7
        w = g[WX].to_numpy(np.float32)
        out.append({"product": st.split(" / ")[1], "z": np.nan_to_num(z), "m": m, "gap": gap, "w": w})
    return out


def build_x(z, m, gap, w, start=True):
    s = np.zeros((len(z), 1), np.float32)
    if start:
        s[0] = 1
    return np.concatenate([z, (~m).astype(np.float32), gap[:, None], s, w], 1).astype(np.float32)


@torch.no_grad()
def rollout_w(model, s, rng):
    """실제 앞 HIST샷 + 기상 이어붙여 HOR샷 생성 → 관측 시퀀스 (HIST+HOR, D)."""
    z0, m0 = s["z"][:HIST], s["m"][:HIST]
    w_all = np.vstack([s["w"], np.repeat(s["w"][-1:], HIST + HOR, 0)])[:HIST + HOR]
    gap = float(np.median(s["gap"][1:HIST]))
    x = build_x(z0, m0, s["gap"][:HIST], w_all[:HIST])
    _, _, _, h = model(torch.tensor(x[None]))
    last = torch.tensor(x[None, -1:])
    msk = m0[-1]
    Z = [*z0]
    for t in range(HOR):
        logit, mu, ls, h = model(last, h)
        wk = torch.softmax(logit[0, 0], -1).numpy()
        k = rng.choice(len(wk), p=wk)
        z = np.where(msk, mu[0, 0, k].numpy() + ls[0, 0, k].exp().numpy() * rng.normal(size=D), 0).clip(-50, 50).astype(np.float32)
        Z.append(z)
        last = torch.tensor(np.concatenate([z, (~msk).astype(np.float32), [gap, 0.0], w_all[HIST + t]]).astype(np.float32)[None, None])
    return np.array(Z, np.float32), np.repeat(msk[None], HIST + HOR, 0), w_all, gap


@torch.no_grad()
def surprise(model, z, m, w, gap):
    x = build_x(z, m, np.full(len(z), gap, np.float32), w)
    logit, mu, ls, _ = model(torch.tensor(x[None, :-1]))
    nll = mixture_nll(logit, mu, ls, torch.tensor(z[None, 1:]), torch.tensor(m[None, 1:].astype(np.float32)))[0].numpy()
    return np.r_[np.nan, nll / np.maximum(m[1:].sum(1), 1)]


def adaptive(z, m, win=30, min_hist=20):
    zc = np.where(m[:, CYC], z[:, CYC], np.nan)
    out = np.full(len(z), np.nan)
    for t in range(min_hist, len(z)):
        h = zc[max(0, t - win):t]
        med = np.nanmedian(h, 0)
        mad = np.maximum(np.nanmedian(np.abs(h - med), 0) * 1.4826, MAD_FLOOR)
        out[t] = np.nanmax(np.abs(zc[t] - med) / mad)
    return out


def signature():
    """10/16 미성형 3샷의 z 변화 (직전 30샷 중앙값 대비), 사이클 변수만."""
    df = pd.read_parquet(OUT / "shots.parquet", columns=["stream", "ts", "reason"] + ZC)
    c = df[df["stream"] == "OURS / CN7"].sort_values("ts").reset_index(drop=True)
    ev = c.index[(c["ts"] >= "2020-10-16 05:55") & (c["ts"] <= "2020-10-16 05:58")]
    base = c.loc[ev.min() - 30:ev.min() - 1, ZC].median()
    sig = np.nan_to_num((c.loc[ev, ZC].mean() - base).to_numpy(np.float32))
    keep = np.zeros(D, bool); keep[CYC] = True
    sig[~keep] = 0
    print("주입 패턴 (z, 절댓값 0.5 이상):", {FEATS[i]: round(float(v), 2) for i, v in enumerate(sig) if abs(v) >= 0.5})
    return sig


# ---------------------------------------------------------------- 1. 고장 주입
def inject():
    rng = np.random.default_rng(SEED)
    model, it, _ = _best("W", WX)
    print(f"기상 시뮬레이터: W iter {it}")
    sig = signature()
    starts = our_start_sessions()
    print(f"시작 세션 {len(starts)}개 × {REPS}회")
    base, rows = [], []
    for s in starts:
        for _ in range(REPS):
            z, m, w, gap = rollout_w(model, s, rng)
            base.append((s["product"], z, m, w, gap, surprise(model, z, m, w, gap), adaptive(z, m)))
    thr = {}
    for det, k in (("surprise", 5), ("adaptive", 6)):
        allv = np.concatenate([b[k][HIST + 1:] for b in base])
        thr[det] = float(np.nanquantile(allv, 0.99))
    print("임계 (주입 없는 시뮬레이션 99%):", {k: round(v, 3) for k, v in thr.items()})
    for prod, z, m, w, gap, _, _ in base:
        for sc in SCALES:
            for L in LENS:
                t0 = HIST + int(rng.integers(50, 250))
                zi = z.copy()
                zi[t0:t0 + L] += sc * sig * m[t0:t0 + L]
                scores = {"surprise": surprise(model, zi, m, w, gap), "adaptive": adaptive(zi, m)}
                for det, sco in scores.items():
                    hit = np.where(np.nan_to_num(sco[t0:t0 + 6]) > thr[det])[0]
                    rows.append({"product": prod, "detector": det, "scale": sc, "length": L,
                                 "lag": int(hit[0]) if len(hit) else 99})
    r = pd.DataFrame(rows)
    out = (r.groupby(["detector", "scale"]).agg(n=("lag", "size"), within0=("lag", lambda x: (x <= 0).mean()),
                                                within2=("lag", lambda x: (x <= 2).mean()), within5=("lag", lambda x: (x <= 5).mean()))
           .reset_index())
    out.to_csv(OUT / "pipeline_inject.csv", index=False)
    pd.Series(thr).to_json(OUT / "pipeline_thresholds.json")
    print("[1] 고장 주입 감도 (오경보 1% 임계, 주입 시작부터 n샷 안 검출률)"); print(out.round(3).to_string(index=False))
    for det in thr:
        ok = out[(out["detector"] == det) & (out["within2"] >= 0.9)]
        print(f"  {det}: 2샷 안 90% 이상 검출되는 최소 크기 = {ok['scale'].min() if len(ok) else '없음 (×2까지)'}")


# ---------------------------------------------------------------- 2. 실제 오경보 보정 확인 + 검사량 계획
def plan(rr: float):
    model, _, _ = _best("W", WX)
    thr = pd.read_json(OUT / "pipeline_thresholds.json", typ="series")
    df = pd.read_parquet(OUT / "shots.parquet")
    f = pd.read_parquet(OUT / "factors.parquet", columns=WX)
    df = pd.concat([df, f], axis=1)
    t = df[(df["split"] == "test")].copy()
    t["surprise"], t["adaptive"] = np.nan, np.nan
    for (st, ss), g in t.groupby(["stream", "session"], sort=False):
        if len(g) < 2:
            continue
        z = g[ZC].to_numpy(np.float32); m = ~np.isnan(z); z = np.nan_to_num(z)
        gap = float(np.nanmedian(g["gap_s"].to_numpy(np.float32)[1:])) if len(g) > 2 else 0.0
        gap = np.log1p(min(max(gap, 0), 1800)) / 7
        t.loc[g.index, "surprise"] = surprise(model, z, m, g[WX].to_numpy(np.float32), gap)
        t.loc[g.index, "adaptive"] = adaptive(z, m)
    t["alarm_s"], t["alarm_a"] = t["surprise"] > thr["surprise"], t["adaptive"] > thr["adaptive"]
    good = t["y"].fillna(0) == 0
    calib = pd.DataFrame([{"product": p, "detector": det, "good_shots": int((good & (t["stream"] == p) & t[det.replace("alarm", "x")].notna()).sum()) if False else int((good & (t["stream"] == p)).sum()),
                           "real_false_alarm_%": 100 * t.loc[good & (t["stream"] == p), col].mean(),
                           "defects_alarmed": f"{int(t.loc[(t['y'] == 1) & (t['stream'] == p), col].sum())}/{int((t['y'] == 1).sum() if False else ((t['y'] == 1) & (t['stream'] == p)).sum())}"}
                          for p in t["stream"].unique() for det, col in (("surprise", "alarm_s"), ("adaptive", "alarm_a"))])
    calib["ok(0.5~2%)"] = calib["real_false_alarm_%"].between(0.5, 2)
    calib.to_csv(OUT / "pipeline_calib.csv", index=False)
    print("[2a] 시뮬레이터로 정한 임계(오경보 1%)를 실제 10/16 이후 샷에 적용"); print(calib.round(2).to_string(index=False))
    # 검사량 계획 (적응형 급변 경보 기준)
    t["date"] = t["ts"].dt.date
    chg = t.groupby("stream")["lot"].transform(lambda s: s.ne(s.shift()) & s.shift().notna())
    t["after_order"] = False
    for st, g in t.groupby("stream"):
        for i in np.where(chg.loc[g.index].to_numpy())[0]:
            t.loc[g.index[i:i + 50], "after_order"] = True
    day = t.groupby(["stream", "date"]).agg(shots=("ts", "size"), alarm=("alarm_a", "mean"), order=("after_order", "mean"),
                                            rh=("rh", "mean"), defects=("y", "sum")).reset_index()
    day["rand"] = 0.02 * rr ** day["rh"]
    day["union_alarm_order"] = t.groupby(["stream", "date"]).apply(lambda g: (g["alarm_a"] | g["after_order"]).mean()).to_numpy()
    day["inspect_%"] = 100 * (day["union_alarm_order"] + day["rand"] * (1 - day["union_alarm_order"]))
    day[["alarm", "order", "rand", "union_alarm_order"]] *= 100
    day.to_csv(OUT / "pipeline_plan.csv", index=False)
    print(f"[2b] 날짜별 검사량 계획 (경보 + 생산지시 교체 후 50샷 + 무작위 2%×RR^습도z, RR={rr:.3f})")
    print(day[day["shots"] >= 20].round(2).to_string(index=False))


def main():
    rng = np.random.default_rng(SEED)
    step = sys.argv[1] if len(sys.argv) > 1 else "all"
    rr = 1.0
    if step in ("risk", "all", "plan"):
        rr = lot_risk(rng)
    if step in ("inject", "all"):
        inject()
    if step in ("plan", "all"):
        plan(rr)


if __name__ == "__main__":
    main()
