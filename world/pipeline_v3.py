"""v3 파이프라인 시험: 시뮬레이터(월드 모델 v3) + 탐지 모델(팀원 AE) + 모델 위험 점수. python -m world.pipeline_v3 [inject|plan|all]

설정 (2026-10-04, 결과 보기 전 고정)
  시뮬레이터 : world.v3 판정에서 채택된 변형(OW > O > base 순, seed 42). 시작점 = CN7·RG3 학습 구간 세션(≥64샷) 앞 32샷
               + 그 세션의 실제 기상, 생산지시 경과는 샷마다 1씩 증가. 300샷 생성, 시작점마다 10회
  원값 복원  : z × 척도 + 중앙값 (world.data와 같은 계산: CN7·RG3 10/16 이전 기준)
  탐지 모델  : 팀원 AE (run_eval_ae.py와 같은 설정: 사이클 13변수 원값, 첫 라벨 직전 30일 미라벨, 마지막 20%로 임계 99.5%,
               점수 = 재구성 MSE ÷ 같은 흐름 직전 30샷 중앙값, 직전 20샷 미만이면 판정 불가)
  고장 주입  : 10/16 미성형 3샷에서 실측한 원값 변화(twin.sim.A_SHIFT: 사출속도 +5.3, 사출시간 −0.12, 충전시간 −0.13 등)를
               ×0.25/0.5/1/2 크기, 1~3샷 길이로 50~250번째 생성 샷에 넣음 (그 뒤 원래 흐름 복귀)
               보고: 주입 없는 시뮬레이션의 AE 경고율(실제 양품 경고율 1.5~2.5%와 비교), 주입 시작부터 0/2/5샷 안 검출률 = '감도'
  위험 점수  : 채택 시뮬레이터의 다음 샷 급변 확률 × 로트 위험(습도 RR^z, world.pipeline_sim B 모듈, 시간 순위 포함 모델)
  평가(plan) : 실제 CN7·RG3 10/16 이후. (1) AE 경고 (2) 위험 점수 상위 10%(블록별) (3) 둘의 결합(경고 우선 + 나머지 위험 순위)
               제품별 Recall@10% + 블록 원형 순열 p(2,000회). 판정: 위험 점수 단독 p < 0.05면 '정보 있음'
결과: outputs/world/pv3_{inject,plan}.csv
"""
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from src.config import FEATS, OUT_DIR, SEED
from src.metrics import inclusion_prob
from twin.sim import A_SHIFT
from .data import TEST_START, resolution
from .explore import CYC, best_model, calib
from .factors import GROUPS, _best, jump_scores
from .model import D, OUT
from .pipeline_sim import lot_risk

ZC = [f"z_{c}" for c in FEATS]
CYCLE = [c for c in FEATS if "Temperature" not in c and c not in ("Clamp_Open_Position", "Average_Screw_RPM")]
SCALES, LENS, REPS, HIST, HOR = (0.25, 0.5, 1.0, 2.0), (1, 2, 3), 10, 32, 300


def chosen_sim():
    t = pd.read_csv(OUT / "v3_compare.csv", header=[0, 1], index_col=0)
    for name in ("OW", "O"):
        ok = (t[("nll_gain", name)] > 0).all() and (t[("auc_gain", name)] > 0).all()
        if ok:
            return name
    return "base"


def extras_for(name):
    return {"OW": GROUPS["O"] + GROUPS["W"], "O": GROUPS["O"], "base": []}[name]


def ours_stats():
    df = pd.read_parquet(OUT / "shots.parquet", columns=["stream", "ts"] + FEATS)
    st = {}
    for s, g in df[df["stream"].str.startswith("OURS")].groupby("stream"):
        R = g.loc[g["ts"] < TEST_START, FEATS].to_numpy(float)
        med = np.median(R, 0)
        res = np.array([resolution(R[:, j]) for j in range(D)])
        st[s.split(" / ")[1]] = (med, np.maximum(np.median(np.abs(R - med), 0) * 1.4826, res))
    return st


def since_order_map():
    """factors.parquet의 since_order 표준화 계수 (log1p(경과) → z). 학습 분할로 다시 계산."""
    sh = pd.read_parquet(OUT / "shots.parquet", columns=["stream", "split", "lot"])
    new = sh.groupby("stream")["lot"].transform(lambda x: x.ne(x.shift()))
    raw = np.log1p(sh.groupby([sh["stream"], new.astype(int).groupby(sh["stream"]).cumsum()]).cumcount())
    tr = sh["split"] == "train"
    return float(raw[tr].mean()), float(raw[tr].std())


def start_sessions(extra):
    df = pd.read_parquet(OUT / "shots.parquet", columns=["stream", "session", "split", "ts", "gap_s"] + ZC)
    f = pd.read_parquet(OUT / "factors.parquet")
    df = pd.concat([df, f], axis=1)
    df = df[df["stream"].str.startswith("OURS") & (df["split"] == "train")]
    out = []
    for (st, ss), g in df.groupby(["stream", "session"], sort=False):
        if len(g) < 64:
            continue
        z = g[ZC].to_numpy(np.float32); m = ~np.isnan(z)
        out.append({"product": st.split(" / ")[1], "z": np.nan_to_num(z), "m": m, "ts": g["ts"].to_numpy(),
                    "gap": np.log1p(np.nan_to_num(g["gap_s"].to_numpy(np.float32), nan=0).clip(0, 1800)) / 7,
                    "x_extra": g[extra].to_numpy(np.float32) if extra else np.zeros((len(g), 0), np.float32),
                    "since_order_raw": None})
    return out


@torch.no_grad()
def rollout(model, s, extra, so_mu, so_sd, rng):
    n_ex = len(extra)
    ex = s["x_extra"]
    ex_all = np.vstack([ex, np.repeat(ex[-1:], HIST + HOR, 0)])[:HIST + HOR].copy() if n_ex else np.zeros((HIST + HOR, 0), np.float32)
    if "since_order" in extra:
        j = extra.index("since_order")
        k0 = np.expm1(ex[HIST - 1, j] * so_sd + so_mu)                      # 시작 시점 경과 샷 수
        ex_all[HIST:, j] = (np.log1p(k0 + np.arange(1, HOR + 1)) - so_mu) / so_sd
    z0, m0 = s["z"][:HIST], s["m"][:HIST]
    st = np.zeros((HIST, 1), np.float32); st[0] = 1
    x = np.concatenate([z0, (~m0).astype(np.float32), s["gap"][:HIST, None], st, ex_all[:HIST]], 1).astype(np.float32)
    _, _, _, h = model(torch.tensor(x[None]))
    last = torch.tensor(x[None, -1:])
    gap = float(np.median(s["gap"][1:HIST]))
    msk = m0[-1]
    Z = [*z0]
    for t in range(HOR):
        logit, mu, ls, h = model(last, h)
        w = torch.softmax(logit[0, 0], -1).numpy()
        k = rng.choice(len(w), p=w)
        z = np.where(msk, mu[0, 0, k].numpy() + ls[0, 0, k].exp().numpy() * rng.normal(size=D), 0).clip(-50, 50).astype(np.float32)
        Z.append(z)
        last = torch.tensor(np.concatenate([z, (~msk).astype(np.float32), [gap, 0.0], ex_all[HIST + t]]).astype(np.float32)[None, None])
    return np.array(Z, np.float32)


class TeamAE:
    """run_eval_ae.py와 같은 설정의 팀원 AE (제품별)."""

    def __init__(self, prod: str):
        unl = pd.read_parquet(OUT_DIR / "data" / "unlabeled_shots.parquet")
        first = pd.read_parquet(OUT_DIR / "data" / "labeled_shots.parquet").query("product == @prod")["ts"].min()
        tr = unl[(unl["product"] == prod) & (unl["ts"] < first) & (unl["ts"] > first - pd.Timedelta(days=30))].sort_values("ts")
        n = int(len(tr) * 0.8)
        self.sc = StandardScaler().fit(tr[CYCLE].iloc[:n])
        self.m = MLPRegressor(hidden_layer_sizes=(16, 6, 16), activation="relu", solver="adam", max_iter=500,
                              random_state=SEED).fit(self.sc.transform(tr[CYCLE].iloc[:n]), self.sc.transform(tr[CYCLE].iloc[:n]))
        val = tr.iloc[n:]
        r = self.ratio(self.score(val[CYCLE].to_numpy(float)), (val["ts"].diff().dt.total_seconds() / 60 > 30).cumsum().to_numpy())
        self.thr = float(np.nanquantile(r, 0.995))

    def score(self, X):
        Z = self.sc.transform(X)
        return ((self.m.predict(Z) - Z) ** 2).mean(1)

    @staticmethod
    def ratio(sc, sess):
        s = pd.Series(sc)
        base = s.groupby(sess).transform(lambda x: x.shift(1).rolling(30, min_periods=20).median())
        return (s / base).to_numpy()


def inject():
    rng = np.random.default_rng(SEED)
    name = chosen_sim(); extra = extras_for(name)
    model, it, _ = _best(f"v3_{name}_s42", extra)
    print(f"시뮬레이터: v3_{name} (iter {it}), 추가 입력 {extra}")
    stats, (so_mu, so_sd) = ours_stats(), since_order_map()
    aes = {p: TeamAE(p) for p in ("CN7", "RG3")}
    print("AE 임계(비율):", {p: round(a.thr, 2) for p, a in aes.items()})
    shift = np.zeros(len(CYCLE))
    for c, v in A_SHIFT.items():
        if c in CYCLE:
            shift[CYCLE.index(c)] = v
    rows, base_warn = [], []
    for s in start_sessions(extra):
        med, scale = stats[s["product"]]
        ae = aes[s["product"]]
        for _ in range(REPS):
            Z = rollout(model, s, extra, so_mu, so_sd, rng)
            raw = Z * scale + med
            X = pd.DataFrame(raw, columns=FEATS)[CYCLE].to_numpy(float)
            sess = np.zeros(len(X), int)
            r0 = ae.ratio(ae.score(X), sess)
            base_warn.append((s["product"], np.nanmean(r0[HIST:] > ae.thr)))
            for sc in SCALES:
                for L in LENS:
                    t0 = HIST + int(rng.integers(50, 250))
                    Xi = X.copy()
                    Xi[t0:t0 + L] += sc * shift
                    r = ae.ratio(ae.score(Xi), sess)
                    hit = np.where(np.nan_to_num(r[t0:t0 + 6]) > ae.thr)[0]
                    rows.append({"product": s["product"], "scale": sc, "length": L, "lag": int(hit[0]) if len(hit) else 99})
    bw = pd.DataFrame(base_warn, columns=["product", "warn"]).groupby("product")["warn"].mean() * 100
    print("주입 없는 시뮬레이션의 AE 경고율 (%):", bw.round(2).to_dict(), "| 실제 양품 경고율 1.5~2.5% (run_eval_ae)")
    r = pd.DataFrame(rows)
    out = r.groupby(["product", "scale"]).agg(n=("lag", "size"), within0=("lag", lambda x: (x <= 0).mean()),
                                              within2=("lag", lambda x: (x <= 2).mean()), within5=("lag", lambda x: (x <= 5).mean())).reset_index()
    out.to_csv(OUT / "pv3_inject.csv", index=False)
    print("[고장 주입 감도: 팀원 AE] 주입 시작부터 n샷 안 경고 비율"); print(out.round(3).to_string(index=False))


def plan():
    rng = np.random.default_rng(SEED)
    rr = lot_risk(rng)
    name = chosen_sim(); extra = extras_for(name)
    model, _, _ = _best(f"v3_{name}_s42", extra)
    _, dthr, _ = calib(best_model())
    df = pd.read_parquet(OUT / "shots.parquet")
    f = pd.read_parquet(OUT / "factors.parquet")
    df = pd.concat([df, f[[c for c in f.columns if c not in df.columns]]], axis=1)
    t = df[df["split"] == "test"].copy()
    t["p_jump"] = np.nan
    for (st, ss), g in t.groupby(["stream", "session"], sort=False):
        if len(g) < 2:
            continue
        z = g[ZC].to_numpy(np.float32); m = ~np.isnan(z); z = np.nan_to_num(z)
        gap = np.log1p(np.nan_to_num(g["gap_s"].to_numpy(np.float32), nan=0).clip(0, 1800))[:, None] / 7
        stt = np.zeros((len(g), 1), np.float32); stt[0] = 1
        x = np.concatenate([z, (~m).astype(np.float32), gap, stt] + ([g[extra].to_numpy(np.float32)] if extra else []), 1)
        pj, _ = jump_scores(model, [(x, z, m)], dthr)[0]
        t.loc[g.index[1:], "p_jump"] = pj
    t["risk"] = t["p_jump"] * rr ** t["rh"].fillna(0)
    # AE 경고 (실제 원값)
    t["ae_warn"] = False
    for p, s in (("CN7", "OURS / CN7"), ("RG3", "OURS / RG3")):
        ae = TeamAE(p)
        g = t[t["stream"] == s].sort_values("ts")
        r = ae.ratio(ae.score(g[CYCLE].to_numpy(float)), (g["ts"].diff().dt.total_seconds() / 60 > 30).cumsum().to_numpy())
        t.loc[g.index, "ae_warn"] = r > ae.thr
    a = t[t["y"].notna()].copy()
    a["block"] = (a.groupby("stream")["ts"].diff().dt.total_seconds() / 60 > 30).cumsum()
    a["combo"] = a["ae_warn"] * 1e6 + a["risk"].fillna(0)
    rows = []
    for prod, g in a.groupby("stream"):
        for score in ("ae_warn", "risk", "combo"):
            gg = g.assign(sc=g[score].astype(float).fillna(0))
            parts = [(inclusion_prob(b["sc"].to_numpy(), 0.10), b["y"].to_numpy().astype(int)) for _, b in gg.groupby("block") if len(b) >= 10]
            found = sum((p * y).sum() for p, y in parts); bad = sum(y.sum() for _, y in parts)
            null = np.array([sum((p * np.roll(y, rng.integers(len(y)))).sum() for p, y in parts) for _ in range(2000)])
            inc = pd.concat([pd.Series(p, index=b.index) for (_, b), (p, _) in zip([x for x in gg.groupby("block") if len(x[1]) >= 10], parts)])
            by = gg.loc[inc.index].assign(inc=inc).query("y == 1").groupby("reason")["inc"].agg(lambda x: f"{x.sum():.1f}/{len(x)}").to_dict()
            rows.append({"product": prod, "score": score, "bad": int(bad), "recall@10%": found / max(bad, 1),
                         "perm_p": (1 + (null >= found - 1e-12).sum()) / 2001, "by_reason": by})
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "pv3_plan.csv", index=False)
    print(f"[실제 평가] 시뮬레이터 v3_{name}, 습도 RR {rr:.3f}"); print(r.round(3).to_string(index=False))


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else "all"
    if step in ("inject", "all"):
        inject()
    if step in ("plan", "all"):
        plan()
