"""추가 외부·운영 요소 검정 (가이드북·문헌 기반). python -m src.world.factors2

요소 (2026-10-04, 결과 보기 전 고정)
  F1 재료 로트·생산지시 교체 : 흐름 안에서 생산지시(lot 키)가 바뀐 뒤 50샷
  F2 수지 체류 시간 대리   : 사이클 시간 ÷ 계량 스트로크(Plasticizing_Position − Cushion_Position), 흐름 안 z
  F3 작업자 설정 변경       : 세션 안 '계단' — 사이클 변수 중 하나라도 직후 20샷 중앙값이 직전 20샷 중앙값에서 3 MAD 이상 이동한 시점, 그 뒤 50샷
  F4 공장 공통 원인         : 서로 다른 사출기의 급변이 같은 5분 창에 겹치는 비율 (냉각수·전력·공압 같은 공통 설비)
  F5 휴일·장기 정지         : 2020년 공휴일 다음 날, 직전 정지 ≥ 12시간 후 세션의 첫 100샷
급변 = 변수별 |Δz| > 실제 검증 99.9% (월드 모델 검정과 같은 정의, 라벨 없음)
검정
  샷 단위(F1·F3·F5): 사건 후 구간의 급변 비율 vs 나머지, 흐름별 사건 위치 원형 이동 순열(300회), p < 0.05
  F4: 5분 창 단위로 '2대 이상 동시 급변' 창 수 vs 설비별 시간 원형 이동 순열(1,000회), p < 0.05
  로트 ERR(F1·F2·F3): 로트별 [생산지시 내 샷 순번 평균은 의미 없으므로 제외] 체류 대리 평균, 설정 변경 횟수/샷 vs ERR/샷,
    제품 내 Spearman 평균, 순열 p < 0.05, 시간 추세 제거 후에도 p < 0.05
결과: outputs/factors/order_change_{shot,lot,common}.csv
"""
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from src.config import FEATS, SEED
from .explore import CYC, best_model, calib
from src.config import OUT_DIR
from .model import OUT

FOUT = OUT_DIR / "factors"

ZC = [f"z_{c}" for c in FEATS]
HOLIDAYS = pd.to_datetime(["2020-01-01", "2020-01-24", "2020-01-25", "2020-01-26", "2020-01-27", "2020-03-01", "2020-04-15",
                           "2020-04-30", "2020-05-05", "2020-06-06", "2020-08-15", "2020-08-17", "2020-09-30", "2020-10-01",
                           "2020-10-02", "2020-10-03", "2020-10-09"]).date
N_PERM = 1000


def load():
    FOUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(OUT / "shots.parquet")
    _, dthr, _ = calib(best_model())
    z = df[ZC].to_numpy(np.float32)
    dz = np.abs(df.groupby(["stream", "session"])[ZC].diff().to_numpy(np.float32))
    df["jump"] = np.nan_to_num(dz[:, CYC] > dthr[CYC]).any(1)
    df.loc[df["pos"] == 0, "jump"] = False
    # F1 생산지시 교체 후 50샷
    chg = df.groupby("stream")["lot"].transform(lambda s: s.ne(s.shift()) & s.shift().notna())
    df["f1"] = _after(df, chg, 50)
    # F2 체류 대리
    stroke = (df["Plasticizing_Position"] - df["Cushion_Position"]).abs()
    r = df["Cycle_Time"] / stroke.where(stroke > 0)
    df["f2"] = r.groupby(df["stream"]).transform(lambda s: (s - s.median()) / ((s - s.median()).abs().median() + 1e-9))
    # F3 설정 변경(계단)
    step = np.zeros(len(df), bool)
    for (_, _), g in df.groupby(["stream", "session"], sort=False):
        if len(g) < 60:
            continue
        Z = pd.DataFrame(g[ZC].to_numpy(np.float32)[:, CYC])
        pre = Z.rolling(20).median().shift(1).to_numpy()                 # t-20 ~ t-1
        post = Z[::-1].rolling(20).median()[::-1].to_numpy()             # t ~ t+19
        mad = (Z - Z.rolling(20).median()).abs().rolling(20).median().shift(1).to_numpy() * 1.4826
        mv = np.nan_to_num(np.abs(post - pre) >= 3 * np.maximum(mad, 1.0)).any(1)
        mv[:21] = False; mv[-20:] = False
        # 연속 구간의 첫 샷만
        first = mv & ~np.r_[False, mv[:-1]]
        step[g.index[first]] = True
    df["f3_event"] = step
    df["f3"] = _after(df, pd.Series(step, index=df.index), 50)
    # F5 휴일 다음 날 / 장기 정지 후 첫 100샷
    long_idle = (df["pos"] == 0) & (df["gap_s"] >= 12 * 3600)
    after_hol = df["ts"].dt.date.isin([(pd.Timestamp(h) + pd.Timedelta(days=1)).date() for h in HOLIDAYS])
    df["f5"] = _after(df, long_idle, 100) | after_hol
    return df


def _after(df, ev: pd.Series, n: int) -> pd.Series:
    """흐름 안에서 사건 시점부터 n샷 구간 표시."""
    out = np.zeros(len(df), bool)
    for _, g in df.groupby("stream", sort=False):
        idx = g.index.to_numpy()
        e = np.where(ev.loc[idx].to_numpy())[0]
        for i in e:
            out[idx[i:i + n]] = True
    return pd.Series(out, index=df.index)


def shot_tests(df, rng):
    rows = []
    for f in ("f1", "f3", "f5"):
        obs_in, obs_out = df.loc[df[f], "jump"].mean(), df.loc[~df[f], "jump"].mean()
        obs = obs_in - obs_out
        null = []
        groups = [g.to_numpy() for _, g in df.groupby("stream", sort=False).indices.items()] if False else list(df.groupby("stream", sort=False).indices.values())
        fv, jv = df[f].to_numpy(), df["jump"].to_numpy()
        for _ in range(300):
            sh = np.empty(len(df), bool)
            for ix in groups:
                sh[ix] = np.roll(fv[ix], rng.integers(len(ix)))
            null.append(jv[sh].mean() - jv[~sh].mean())
        rows.append({"factor": f, "shots_in": int(df[f].sum()), "jump_rate_in_%": 100 * obs_in, "jump_rate_out_%": 100 * obs_out,
                     "perm_p": (1 + np.sum(np.array(null) >= obs)) / 301})
    # F2 체류 대리: 급변 샷과 아닌 샷의 직전 20샷 체류 평균 비교 (순위 AUC)
    d = df.dropna(subset=["f2"])
    prior = d.groupby(["stream", "session"])["f2"].transform(lambda s: s.shift(1).rolling(20, min_periods=5).mean())
    ok = prior.notna()
    y, s = d.loc[ok, "jump"].to_numpy(), prior[ok].to_numpy()
    r = rankdata(s); auc = (r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum())
    rows.append({"factor": "f2 (직전 20샷 체류 대리 → 급변 AUC)", "shots_in": int(ok.sum()), "jump_rate_in_%": np.nan, "jump_rate_out_%": np.nan, "perm_p": np.nan, "auc": auc})
    t = pd.DataFrame(rows)
    t.to_csv(FOUT / "order_change_shot.csv", index=False)
    print("[샷 단위] 사건 후 구간 급변 비율"); print(t.round(4).to_string(index=False))


def common_cause(df, rng):
    d = df[df["jump"]][["equip", "ts"]].copy()
    d["win"] = d["ts"].dt.floor("5min")
    span = (df["ts"].min().floor("5min"), df["ts"].max().ceil("5min"))
    n_win = int((span[1] - span[0]) / pd.Timedelta("5min")) + 1
    M = {e: np.bincount(((g["win"] - span[0]) / pd.Timedelta("5min")).astype(int), minlength=n_win) > 0 for e, g in d.groupby("equip")}
    # 각 설비의 가동 창(급변 여부와 무관하게 샷이 있는 창)만 비교 대상
    act = {e: np.bincount(((g["ts"].dt.floor("5min") - span[0]) / pd.Timedelta("5min")).astype(int), minlength=n_win) > 0
           for e, g in df.groupby("equip")}
    both_active = np.sum([act[e] for e in act], 0) >= 2
    obs = (np.sum([M[e] for e in M], 0) >= 2)[both_active].sum()
    null = []
    for _ in range(N_PERM):
        S = np.sum([np.roll(M[e], rng.integers(n_win)) & act[e] for e in M], 0)
        null.append((S >= 2)[both_active].sum())
    t = pd.DataFrame([{"machines": len(M), "windows_2plus_active": int(both_active.sum()), "sync_jump_windows": int(obs),
                       "expected": float(np.mean(null)), "ratio": obs / max(np.mean(null), 1e-9), "perm_p": (1 + np.sum(np.array(null) >= obs)) / (N_PERM + 1)}])
    t.to_csv(FOUT / "order_change_common.csv", index=False)
    print("[공장 공통 원인] 서로 다른 사출기 급변이 같은 5분에 겹친 창"); print(t.round(3).to_string(index=False))


def lot_tests(df, rng):
    d = df[~df["stream"].str.startswith("OURS") & df["err"].notna()]
    L = d.groupby(["product", "lot"]).agg(n=("err", "size"), err=("err", "first"), t=("ts", "median"), f2=("f2", "mean"),
                                           f3=("f3_event", "sum"), jump=("jump", "mean")).reset_index()
    L = L[L["n"] >= 50]
    L["rate"], L["f3"], L["t_rank"] = L["err"] / L["n"], L["f3"] / L["n"], L["t"].astype("int64")

    def within(df_, x, partial):
        def one(g):
            if len(g) < 5 or g[x].nunique() < 2 or g["rate"].nunique() < 2:
                return np.nan
            if not partial:
                return spearmanr(g[x], g["rate"]).statistic
            rx, ry, rt = (rankdata(g[c]) for c in (x, "rate", "t_rank"))
            ex = rx - np.polyval(np.polyfit(rt, rx, 1), rt); ey = ry - np.polyval(np.polyfit(rt, ry, 1), rt)
            return np.corrcoef(ex, ey)[0, 1]
        r = df_.groupby("product").apply(one)
        return np.nanmean(r), int(r.notna().sum())

    rows = []
    for x, name in (("f2", "체류 대리"), ("f3", "설정 변경/샷"), ("jump", "급변 비율")):
        for partial in (False, True):
            obs, n = within(L, x, partial)
            null = [within(L.assign(rate=L.groupby("product")["rate"].transform(lambda s: rng.permutation(s.to_numpy()))), x, partial)[0] for _ in range(300)]
            rows.append({"factor": name, "time_trend_removed": partial, "products": n, "lots": len(L), "mean_rho": obs,
                         "perm_p(양측)": (1 + np.sum(np.abs(null) >= abs(obs))) / 301})
    t = pd.DataFrame(rows)
    t.to_csv(FOUT / "order_change_lot.csv", index=False)
    print("[로트 ERR]"); print(t.round(3).to_string(index=False))


def main():
    rng = np.random.default_rng(SEED)
    df = load()
    print(f"샷 {len(df):,}, 급변 샷 {df['jump'].mean():.2%}, 생산지시 교체 후 구간 {df['f1'].mean():.1%}, 설정 변경 {int(df['f3_event'].sum())}회, 휴일·장기 정지 후 {df['f5'].mean():.1%}")
    shot_tests(df, rng)
    common_cause(df, rng)
    lot_tests(df, rng)


if __name__ == "__main__":
    main()
