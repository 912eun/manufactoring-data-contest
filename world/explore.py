"""3·4단계: 월드 모델 자유 실행으로 '스스로 생기는 비정상' 찾기 + 실제 데이터 검증. python -m world.explore [rollout|check]

모델 선택 (2026-10-04, 결과 보기 전 고정): 저장된 체크포인트 중 검증 평균 NLL(val_nll_var)이 가장 낮은 것.
자유 실행 (rollout)
  - 시작점: 검증 흐름과 CN7·RG3 학습 구간(10/16 이전)의 세션 중 64샷 이상인 것에서, 앞 32샷을 실제 값으로 넣고 300샷 생성
  - 생성: 혼합 성분을 뽑고 그 성분의 정규분포에서 샘플 (오염 모델·손으로 만든 불량 규칙 없음). 결측 변수는 0 유지
  - 시작점마다 20회 반복 (같은 출발, 다른 무작위)
'비정상' 정의 v2 (라벨 없음, 실제 검증 데이터 기준. 라벨 확인 전에 변경)
  - v1(드문 성분 진입, 전체 최대 |Δz| 99.5%)은 퇴화: 최하위 성분도 실제 사용 12%라 '드문' 국면이 아니었고(궤적 26%가 2샷 만에 진입),
    |Δz| 임계가 ±50 잘림 값에 지배돼 51.6 → 거의 0%. → 변수별 임계로 변경
  - 이탈: 사이클 변수 |z|가 그 변수의 실제 99.9% 분위수(잘림 제외)를 5샷 연속 넘음
  - 급변: 사이클 변수 |Δz|가 그 변수의 실제 99.9% 분위수(잘림 제외)를 넘음
선행 조건: 비정상 직전 20샷 vs 같은 시점 비정상 없는 궤적의 20샷 → 변수별 수준·추세 차이(표준화 평균 차)
실제 검증 (check)
  (a) test(CN7·RG3 10/16 이후): 실제 이력으로 계산한 샷별 놀람(NLL/변수)과 급변 비율(변수별 임계 대비 최대)을 점수로,
      블록(30분 간격)마다 상위 10% 검사 Recall + 원형 순열 p(2,000회). 제품별 p < 0.05면 '실제 불량과 연결'
  (b) 다른 제품 로트: 로트별 급변 샷 비율(또는 평균 놀람)과 ERR/샷의 제품 내 Spearman 평균, 제품 내 순열 p < 0.05
결과: outputs/world/{rollout_events.csv, precursors.csv, check_test.csv, check_lots.csv}
"""
import sys

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from src.config import FEATS, SEED
from src.metrics import inclusion_prob
from .model import D, OUT, WorldModel, load_sessions, mixture_nll

CYC = [i for i, c in enumerate(FEATS) if "Temperature" not in c and c not in ("Clamp_Open_Position",)]
HIST, HORIZON, REPS = 32, 300, 10


def best_model() -> WorldModel:
    log = pd.read_csv(OUT / "train_log.csv")
    log = log[log["iter"].isin([int(f.stem.split("_")[1]) for f in (OUT / "ckpt").glob("iter_*.pt")])]
    it = int(log.loc[log["val_nll_var"].idxmin(), "iter"])
    s = torch.load(OUT / "ckpt" / f"iter_{it}.pt", weights_only=False, map_location="cpu")
    m = WorldModel(); m.load_state_dict(s["model"]); m.eval()
    print(f"모델: ckpt iter {it} (검증 평균 NLL {log['val_nll_var'].min():.3f})")
    return m


@torch.no_grad()
def posterior(model, x, z, msk):
    """실제 시퀀스에 대한 샷별 [놀람(NLL/관측 변수 수), 성분 사후확률 K]. 첫 샷은 NaN."""
    logit, mu, ls, _ = model(torch.tensor(x[None, :-1]))
    y, m = torch.tensor(z[None, 1:]), torch.tensor(msk[None, 1:].astype(np.float32))
    nll = mixture_nll(logit, mu, ls, y, m)[0].numpy() / np.maximum(msk[1:].sum(1), 1)
    lp = (-0.5 * ((y.unsqueeze(-2) - mu) / ls.exp()) ** 2 - ls) * m.unsqueeze(-2)
    post = torch.softmax(torch.log_softmax(logit, -1) + lp.sum(-1), -1)[0].numpy()
    return np.r_[np.nan, nll], np.vstack([np.full(post.shape[1], np.nan), post])


def calib(model):
    """실제 검증 데이터로 변수별 임계 (v2): |z|와 |Δz|의 99.9% 분위수 (±50 잘림 값 제외)."""
    va = load_sessions("val")
    Zs, Ds, P = [], [], []
    for x, z, m in va:
        _, post = posterior(model, x, z, m)
        P.append(post[1:])
        zz = np.where(m, np.abs(z), np.nan)
        dd = np.where(m[1:] & m[:-1], np.abs(np.diff(z, axis=0)), np.nan)
        Zs.append(zz); Ds.append(dd)
    Z, Dd = np.vstack(Zs), np.vstack(Ds)
    Z[Z >= 50] = np.nan
    Dd[Dd >= 50] = np.nan
    return np.nanquantile(Z, 0.999, axis=0), np.nanquantile(Dd, 0.999, axis=0), np.vstack(P).mean(0)


@torch.no_grad()
def rollout(model, x0, msk, rng, n):
    """x0: 실제 앞 HIST샷 입력. 반환: 생성 z (n, D), 매 샷 성분 확률(prior) (n, K)."""
    _, _, _, h = model(torch.tensor(x0[None]))
    last = torch.tensor(x0[None, -1:])
    Zs, Ws = [], []
    gap = x0[-1, 2 * D]
    for t in range(n):
        logit, mu, ls, h = model(last, h)
        w = torch.softmax(logit[0, 0], -1).numpy()
        k = rng.choice(len(w), p=w)
        z = mu[0, 0, k].numpy() + ls[0, 0, k].exp().numpy() * rng.normal(size=D)
        z = np.where(msk, z, 0.0).clip(-50, 50)
        Zs.append(z); Ws.append(w)
        nxt = np.concatenate([z, (~msk).astype(np.float32), [gap, 0.0]]).astype(np.float32)
        last = torch.tensor(nxt[None, None])
    return np.array(Zs), np.array(Ws)


def run_rollouts():
    model = best_model()
    zthr, dthr, wmean = calib(model)
    print("변수별 임계 (실제 검증 99.9%): |z|", dict(zip([FEATS[i] for i in CYC], np.round(zthr[CYC], 1))))
    print("                              |Δz|", dict(zip([FEATS[i] for i in CYC], np.round(dthr[CYC], 1))))
    rng = np.random.default_rng(SEED)
    starts = [s for s in load_sessions("val") if len(s[0]) >= 64]
    ours = [s for s in load_sessions("train") if len(s[0]) >= 64]   # 학습 분할 안에 CN7·RG3 10/16 이전 세션 포함
    starts = starts + ours
    ev, pre = [], []
    for si, (x, z, m) in enumerate(starts):
        msk = m[0]
        for r in range(REPS):
            Zg, W = rollout(model, x[:HIST], msk, rng, HORIZON)
            zz = np.vstack([z[HIST - 1:HIST], Zg])
            cm = msk[CYC]
            jumpv = (np.abs(np.diff(zz[:, CYC], axis=0)) > dthr[CYC]) & cm          # 샷 × 변수
            outv = (np.abs(Zg[:, CYC]) > zthr[CYC]) & cm
            out5 = np.array([np.convolve(outv[:, j], np.ones(5, int), "full")[:len(outv)] >= 5 for j in range(len(CYC))]).T
            jump, excur = jumpv.any(1), out5.any(1)
            first = np.where(jump | excur)[0]
            t_ev = int(first[0]) if len(first) else -1
            var = ""
            if t_ev >= 0:
                vv = (jumpv[t_ev] | out5[t_ev])
                var = ";".join(FEATS[CYC[j]] for j in np.where(vv)[0])
            ev.append({"start": si, "rep": r, "event": t_ev >= 0, "t": t_ev,
                       "type": ("excursion" if (t_ev >= 0 and excur[t_ev]) else "jump") if t_ev >= 0 else "", "vars": var,
                       "n_jump": int(jump.sum()), "n_excursion_shots": int(excur.sum())})
            if t_ev >= 25:
                pre.append(np.r_[1, Zg[t_ev - 20:t_ev].mean(0), Zg[t_ev - 5:t_ev].mean(0) - Zg[t_ev - 20:t_ev - 15].mean(0)])
            elif t_ev < 0:
                t = rng.integers(25, HORIZON)
                pre.append(np.r_[0, Zg[t - 20:t].mean(0), Zg[t - 5:t].mean(0) - Zg[t - 20:t - 15].mean(0)])
    ev = pd.DataFrame(ev)
    ev.to_csv(OUT / "rollout_events.csv", index=False)
    P = np.array(pre)
    cols = [f"lvl_{c}" for c in FEATS] + [f"trend_{c}" for c in FEATS]
    a, b = P[P[:, 0] == 1, 1:], P[P[:, 0] == 0, 1:]
    d = (a.mean(0) - b.mean(0)) / np.sqrt((a.var(0) + b.var(0)) / 2 + 1e-9)
    prec = pd.DataFrame({"feature": cols, "effect_size": d}).sort_values("effect_size", key=np.abs, ascending=False)
    prec.to_csv(OUT / "precursors.csv", index=False)
    print(f"궤적 {len(ev)}개 중 비정상 발생 {ev['event'].mean():.1%} (급변 {(ev['type'] == 'jump').mean():.1%}, 이탈 {(ev['type'] == 'excursion').mean():.1%}),"
          f" 발생 시점 중앙값 {ev.loc[ev['event'], 't'].median():.0f}샷")
    print("처음 비정상이 난 변수 (상위):", ev.loc[ev["event"], "vars"].str.split(";").explode().value_counts().head(8).to_dict())
    print("선행 조건 (비정상 직전 20샷 vs 비정상 없는 궤적, 효과 크기 상위 12):")
    print(prec.head(12).round(2).to_string(index=False))


def check():
    from .model import ZC
    model = best_model()
    zthr, dthr, _ = calib(model)
    df = pd.read_parquet(OUT / "shots.parquet")
    # (a) test
    t = df[df["split"] == "test"].copy()
    out = []
    for (st, ss), g in t.groupby(["stream", "session"], sort=False):
        if len(g) < 2:                       # 1샷 세션은 다음 샷 예측이 없음
            continue
        z = g[ZC].to_numpy(np.float32); m = ~np.isnan(z); zf = np.nan_to_num(z)
        gap = np.log1p(np.nan_to_num(g["gap_s"].to_numpy(np.float32), nan=0).clip(0, 1800))[:, None] / 7
        startf = np.zeros((len(g), 1), np.float32); startf[0] = 1
        x = np.concatenate([zf, (~m).astype(np.float32), gap, startf], 1)
        nll, post = posterior(model, x, zf, m)
        dz = np.vstack([np.zeros((1, D)), np.abs(np.diff(zf, axis=0))]) * m
        exceed = (dz[:, CYC] / dthr[CYC]).max(1)                     # 변수별 급변 임계 대비 최대 비율
        out.append(g[["stream", "session", "ts", "y", "reason"]].assign(surprise=nll, exceed=exceed))
    a = pd.concat(out)
    a = a[a["y"].notna()].copy()
    a["block"] = (a.groupby("stream")["ts"].diff().dt.total_seconds() / 60 > 30).cumsum()
    rng = np.random.default_rng(SEED)
    rows = []
    for prod, g in a.groupby("stream"):
        for score in ("surprise", "exceed"):
            gg = g.dropna(subset=[score])
            parts = [(inclusion_prob(b[score].to_numpy(), 0.10), b["y"].to_numpy().astype(int)) for _, b in gg.groupby("block") if len(b) >= 10]
            found = sum((p * y).sum() for p, y in parts); bad = sum(y.sum() for _, y in parts)
            null = np.array([sum((p * np.roll(y, rng.integers(len(y)))).sum() for p, y in parts) for _ in range(2000)])
            rows.append({"product": prod, "score": score, "bad_shots": int(bad), "recall@10%": found / max(bad, 1),
                         "perm_p": (1 + (null >= found - 1e-12).sum()) / 2001,
                         "by_reason": gg.assign(inc=np.concatenate([p for p, _ in parts]) if parts else 0).query("y == 1").groupby("reason")["inc"].agg(lambda x: f"{x.sum():.1f}/{len(x)}").to_dict()})
    ra = pd.DataFrame(rows)
    ra.to_csv(OUT / "check_test.csv", index=False)
    print("(a) 실제 불량 (test, 블록별 상위 10%):"); print(ra.round(3).to_string(index=False))
    # (b) 다른 제품 로트
    o = df[(~df["stream"].str.startswith("OURS")) & df["err"].notna()].copy()
    rows = []
    for st, g in o.groupby("stream", sort=False):
        res = []
        for ss, s in g.groupby("session", sort=False):
            if len(s) < 8:
                continue
            z = s[ZC].to_numpy(np.float32); m = ~np.isnan(z); zf = np.nan_to_num(z)
            gap = np.log1p(np.nan_to_num(s["gap_s"].to_numpy(np.float32), nan=0).clip(0, 1800))[:, None] / 7
            startf = np.zeros((len(s), 1), np.float32); startf[0] = 1
            nll, post = posterior(model, np.concatenate([zf, (~m).astype(np.float32), gap, startf], 1), zf, m)
            dz = np.vstack([np.zeros((1, D)), np.abs(np.diff(zf, axis=0))]) * m
            res.append(s[["lot", "err", "product"]].assign(surprise=nll, rare=((dz[:, CYC] / dthr[CYC]).max(1) > 1)))
        if res:
            rows.append(pd.concat(res))
    L = pd.concat(rows).groupby(["product", "lot"]).agg(n=("err", "size"), err=("err", "first"), surprise=("surprise", "mean"), rare=("rare", "mean")).reset_index()
    L = L[L["n"] >= 50]
    L["rate"] = L["err"] / L["n"]
    res = []
    for score in ("surprise", "rare"):
        def mean_rho(df_):
            r = df_.groupby("product").apply(lambda g: spearmanr(g[score], g["rate"]).statistic if len(g) >= 5 and g[score].nunique() > 1 and g["rate"].nunique() > 1 else np.nan)
            return np.nanmean(r), int(r.notna().sum())
        obs, n_prod = mean_rho(L)
        null = [mean_rho(L.assign(rate=L.groupby("product")["rate"].transform(lambda s: rng.permutation(s.to_numpy()))))[0] for _ in range(500)]
        res.append({"score": score, "products": n_prod, "lots": len(L), "mean_rho": obs, "perm_p": (1 + (np.array(null) >= obs).sum()) / 501})
    rb = pd.DataFrame(res)
    rb.to_csv(OUT / "check_lots.csv", index=False)
    print("(b) 다른 제품 로트 ERR:"); print(rb.round(3).to_string(index=False))


if __name__ == "__main__":
    {"rollout": run_rollouts, "check": check}[sys.argv[1] if len(sys.argv) > 1 else "rollout"]()
