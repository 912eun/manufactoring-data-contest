"""월드 모델 v8: 오염 없는 분할로 사전학습 → 긴 생성 기준 선택 → 대회 데이터 미세조정 → 외삽 판정. python -m src.world.v8 [pretrain|select|finetune|gate|all]

왜 다시 하나 (2026-10-07): v2~v7의 현실성 판정에 쓴 CN7·RG3 세션 19개(10/16 이전)가 월드 모델 학습 데이터에 들어 있었음
  (가이드 §3 '학습 구간으로 같은 구간 평가'). 체크포인트도 다른 설비의 한 걸음 NLL로 골라 긴 생성 품질과 무관했음.
  → v2~v7 판정 결과는 낙관적이었던 것으로 기록하고, 아래 분할로 대체한다. 모델 구조는 v7(v6 + 급변 레짐 + DaD) 그대로.

분할 (2026-10-07 사용자 승인, 결과 보기 전 고정)
  ① 사전학습   : 다른 설비 흐름의 train 분할(81개). CN7·RG3 제외. v6 구조 5,000회 → v7 구조(급변 레짐 + DaD) 2,000회
  ② 선택       : 다른 설비 보류 흐름(val 14개)의 60샷 이상 세션 최대 40개에서 앞 32샷 실측 → 최대 300샷 생성, 시작점마다 2회.
                 후보 = v7 단계 체크포인트 400·800·1,200·1,600·2,000회. 점수 = |log 흔들림 비율| + |log 급변 비율| + |log 순변화 비율| + 2 × 구분 점수
                 (탐지 모델 경고율은 이 흐름에 맞는 모델이 없어 제외). 최소 점수 체크포인트 선택
  ③ 미세조정   : CN7·RG3 대회 제공 데이터의 공정값(라벨 미사용). CN7 ~10/20, RG3 ~10/20 (RG3 10/21~23은 판정용으로 뺌).
                 ②의 체크포인트에서 1,000회 고정, 학습률 2e-4, 실측 입력 NLL + DaD. 고르는 단계 없음
  ④ 최종 판정  : CN7 = 외삽 10/27~11/03, RG3 = 제공 라벨 기간 10/21~10/23 (외삽 38샷뿐이라 대신 사용, '독립 외삽 아님'으로 보고)
                 60샷 이상 세션, 앞 32샷 실측 → 나머지(최대 300샷) 생성, 시작점마다 5회. bench.sim과 같은 G1·G2(탐지 모델 3종)·G3 + 구분 점수
                 + 세션 단위 부트스트랩 90% 구간. 비교: 미세조정 전(②) 모델도 같은 판정
결과: outputs/world/v8/
"""
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.config import FEATS, SEED
from . import v4, v5, v6, v7
from .model import D, DEV, OUT as WOUT

OUT = WOUT / "v8"
ZC = [f"z_{c}" for c in FEATS]
CAND = (400, 800, 1200, 1600, 2000)
CUT = {"CN7": ("2000-01-01", "2020-10-21"), "RG3": ("2000-01-01", "2020-10-21")}          # 미세조정 구간 [시작, 끝)
FINAL = {"CN7": ("2020-10-27", "2020-11-07"), "RG3": ("2020-10-21", "2020-10-24")}        # 최종 판정 구간


def load_where(res, keep):
    """keep(df) → bool 마스크로 고른 샷만 세션 단위로."""
    df = pd.read_parquet(WOUT / "shots.parquet", columns=["stream", "session", "split", "ts", "gap_s"] + ZC)
    df = df[keep(df)]
    seqs = []
    for (st, _), g in df.groupby(["stream", "session"], sort=False):
        if len(g) < 8:
            continue
        z = g[ZC].to_numpy(np.float32); m = ~np.isnan(z); z = np.nan_to_num(z)
        gap = np.log1p(np.nan_to_num(g["gap_s"].to_numpy(np.float32), nan=0).clip(0, 1800))[:, None] / 7
        start = np.zeros((len(g), 1), np.float32); start[0] = 1
        x = np.concatenate([z, (~m).astype(np.float32), gap, start, v5.anchors(z, m)], 1).astype(np.float32)
        seqs.append((x, z, m, np.repeat(res[st][None], len(g), 0)))
    return seqs


def fit(model, seqs, iters, lr, dad, tag, rng, gen, every=200):
    """학습 루프. model이 WorldV7이면 DaD 포함 가능. 체크포인트를 OUT/tag/iter_N.pt로 저장."""
    d = OUT / tag; d.mkdir(parents=True, exist_ok=True)
    opt = torch.optim.Adam(model.parameters(), lr)
    log, t0, run = [], time.time(), []
    is7 = isinstance(model, v7.WorldV7)
    for it in range(1, iters + 1):
        x, y, m, r, prev = (t.to(DEV) for t in v5.batch(seqs, rng))
        if is7:
            out, _ = model(x)
            loss = (v7.nll(out, prev, y, m, r) * (m.sum(-1) > 0)).sum() / m.sum()
            if dad:
                B = v7.DAD_B
                loss = loss + v7.dad_loss(model, x[:B], y[:B], m[:B], r[:B], gen)
        else:
            logit, mu, ls, stay, _ = model(x)
            loss = (v6.nll(logit, mu, ls, stay, prev, y, m, r) * (m.sum(-1) > 0)).sum() / m.sum()
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        run.append(loss.item())
        if it % every == 0:
            log.append({"iter": it, "min": round((time.time() - t0) / 60, 1), "train_loss": float(np.mean(run))}); run = []
            pd.DataFrame(log).to_csv(d / "train_log.csv", index=False)
            print(tag, log[-1], flush=True)
            torch.save({"model": model.state_dict(), "it": it}, d / f"iter_{it}.pt")
    return model


def load7(path):
    m = v7.WorldV7(); m.load_state_dict(torch.load(path, weights_only=False, map_location="cpu")["model"]); m.eval()
    return m


def pretrain():
    torch.manual_seed(SEED); rng = np.random.default_rng(SEED)
    gen = torch.Generator(device=DEV); gen.manual_seed(SEED)
    res = v4.stream_res()
    seqs = load_where(res, lambda df: (df["split"] == "train") & ~df["stream"].str.startswith("OURS"))
    print(f"사전학습 세션 {len(seqs)} (CN7·RG3 제외)", flush=True)
    base = fit(v6.WorldV6().to(DEV), seqs, 5000, 1e-3, False, "pre_v6", rng, gen)
    m7 = v7.WorldV7(); m7.base.load_state_dict(base.state_dict()); m7 = m7.to(DEV)
    fit(m7, seqs, 2000, 5e-4, True, "pre_v7", rng, gen)


# ---------------------------------------------------------------- 긴 생성 평가 도구
def session_starts(df, min_len=92):
    out = []
    for (st, ss), g in df.groupby(["stream", "session"], sort=False):
        if len(g) < min_len:
            continue
        g = g.iloc[:32 + 300]
        z = g[ZC].to_numpy(np.float32)
        out.append({"stream": st, "product": st.split(" / ")[1] if st.startswith("OURS") else None, "z": np.nan_to_num(z), "m": ~np.isnan(z),
                    "gap": np.log1p(np.nan_to_num(g["gap_s"].to_numpy(np.float32), nan=0).clip(0, 1800)) / 7})
    return out


def long_stats(z, m, dthr, cyc):
    seg = np.where(m[32:][:, cyc], z[32:, cyc], np.nan)
    spread = np.nanmedian(np.abs(seg - np.nanmedian(seg, 0)), 0) * 1.4826
    dz = np.abs(np.diff(z[31:, cyc], axis=0))
    jump = ((dz > dthr[cyc]) & m[32:][:, cyc]).any(1).mean()
    net = np.median(np.abs(z[-1, cyc] - z[31, cyc]))
    return spread, jump, net


def select():
    from src.simulator.streams import CYC
    rng = np.random.default_rng(SEED)
    df = pd.read_parquet(WOUT / "shots.parquet", columns=["stream", "session", "split", "gap_s"] + ZC)
    va = df[df["split"] == "val"]
    d = va.groupby(["stream", "session"])[ZC].diff().abs().to_numpy(); d[d >= 50] = np.nan
    dthr = np.nanquantile(d, 0.999, axis=0)
    S = session_starts(va)
    S = [S[i] for i in rng.choice(len(S), min(40, len(S)), replace=False)]
    print(f"선택용 보류 흐름 세션 {len(S)}개", flush=True)
    rows = []
    for it in CAND:
        model = load7(OUT / "pre_v7" / f"iter_{it}.pt")
        R, G, segs = [], [], []
        for s in S:
            n = len(s["z"]) - 32
            mm = np.repeat(s["m"][31:32], 32 + n, 0)
            R.append(long_stats(s["z"], s["m"], dthr, CYC)); segs.append((s["stream"], "replay", s["z"][32:, CYC]))
            for _ in range(2):
                z = v7.rollout(model, s, n, rng)
                G.append(long_stats(z, mm, dthr, CYC)); segs.append((s["stream"], "sim", z[32:, CYC]))
        sp_r, sp_g = np.nanmedian([r[0] for r in R], 0), np.nanmedian([g[0] for g in G], 0)
        g1 = float(np.nanmedian(sp_g / np.where(sp_r > 0, sp_r, np.nan)))
        g3 = np.mean([g[1] for g in G]) / max(np.mean([r[1] for r in R]), 1e-6)
        net = np.median([g[2] for g in G]) / max(np.median([r[2] for r in R]), 1e-6)
        dsc = disc_all(segs)
        score = abs(np.log(g1)) + abs(np.log(max(g3, 1e-3))) + abs(np.log(max(net, 1e-3))) + 2 * dsc
        rows.append({"iter": it, "G1": g1, "G3": g3, "net_ratio": net, "disc": dsc, "score": score})
        print(rows[-1], flush=True)
    t = pd.DataFrame(rows); t.to_csv(OUT / "select.csv", index=False)
    best = int(t.loc[t["score"].idxmin(), "iter"])
    print("선택:", best)
    return best


def disc_all(segs, W=64):
    """구분 점수 (흐름 단위 묶음 교차검증)."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import GroupKFold, cross_val_score
    X, y, grp = [], [], []
    for st, kind, z in segs:
        for a in range(0, len(z) - W + 1, W):
            X.append(v4.seg_features(z[a:a + W])); y.append(kind == "replay"); grp.append(st)
    X, y = np.array(X), np.array(y)
    k = min(5, len(set(grp)))
    acc = cross_val_score(HistGradientBoostingClassifier(random_state=SEED), X, y, groups=grp, cv=GroupKFold(k), scoring="balanced_accuracy").mean()
    return abs(acc - 0.5)


def finetune():
    best = int(pd.read_csv(OUT / "select.csv").sort_values("score").iloc[0]["iter"])
    torch.manual_seed(SEED); rng = np.random.default_rng(SEED)
    gen = torch.Generator(device=DEV); gen.manual_seed(SEED)
    res = v4.stream_res()

    def keep(df):
        k = pd.Series(False, index=df.index)
        for p, (a, b) in CUT.items():
            k |= (df["stream"] == f"OURS / {p}") & (df["ts"] >= a) & (df["ts"] < b)
        return k
    seqs = load_where(res, keep)
    print(f"미세조정 세션 {len(seqs)} (사전학습 iter {best})", flush=True)
    model = load7(OUT / "pre_v7" / f"iter_{best}.pt").to(DEV); model.train()
    fit(model, seqs, 1000, 2e-4, True, "finetune", rng, gen)


def gate():
    """최종 판정: 미세조정 모델과 미세조정 전 모델."""
    from src.simulator import detectors as det
    from src.simulator.streams import CYC, quantize_z, seg_stats, to_raw, z_stats, ours, jump_thr
    rng = np.random.default_rng(SEED)
    df = ours(); stats = z_stats(df); dthr = jump_thr()
    best = int(pd.read_csv(OUT / "select.csv").sort_values("score").iloc[0]["iter"])
    models = {"사전학습만": load7(OUT / "pre_v7" / f"iter_{best}.pt"), "미세조정": load7(OUT / "finetune" / "iter_1000.pt")}
    dets = {p: {n: det.load(n, p) for n in det.REGISTRY} for p in ("CN7", "RG3")}
    rows, segs = [], []
    for p, (a, b) in FINAL.items():
        g = df[(df["product"] == p) & (df["ts"] >= a) & (df["ts"] < b)]
        S = session_starts(g)
        print(f"{p} 최종 판정 세션 {len(S)}개 ({a}~{b})", flush=True)
        for si, s in enumerate(S):
            n = len(s["z"]) - 32
            sp, jp, wn = seg_stats(s["z"], s["m"], to_raw(s["z"], stats, p), dets[p], dthr)
            rows.append({"product": p, "model": "실측", "start": si, "n": n, "jump": jp.mean(), **{f"sp{j}": v for j, v in enumerate(sp)},
                         **{f"warn_{k}": v.sum() for k, v in wn.items()}, "shots": len(jp)})
            segs.append((p, "실측", f"{p}{si}", s["z"][32:, CYC]))
            for name, model in models.items():
                mm = np.repeat(s["m"][31:32], 32 + n, 0)
                for _ in range(5):
                    z = v7.rollout(model, s, n, rng)
                    z[32:] = quantize_z(z, stats, p)[32:]
                    sp, jp, wn = seg_stats(z, mm, to_raw(z, stats, p), dets[p], dthr)
                    rows.append({"product": p, "model": name, "start": si, "n": n, "jump": jp.mean(), **{f"sp{j}": v for j, v in enumerate(sp)},
                                 **{f"warn_{k}": v.sum() for k, v in wn.items()}, "shots": len(jp)})
                    segs.append((p, name, f"{p}{si}", z[32:, CYC]))
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "gate_detail.csv", index=False)
    spc = [c for c in d if c.startswith("sp")]
    out = []
    for p, g in d.groupby("product"):
        real = g[g["model"] == "실측"]
        for name in models:
            s_ = g[g["model"] == name]

            def ratios(rs, ss):
                r = {"G1": float((ss[spc].median() / rs[spc].median().replace(0, np.nan)).median()),
                     "G3": (ss["jump"] * ss["shots"]).sum() / ss["shots"].sum() / max((rs["jump"] * rs["shots"]).sum() / rs["shots"].sum(), 1e-9)}
                for k in det.REGISTRY:
                    rw = rs[f"warn_{k}"].sum() / rs["shots"].sum()
                    r[f"G2_{k}"] = (ss[f"warn_{k}"].sum() / ss["shots"].sum()) / rw if rw > 0 else np.nan
                return r
            r0 = ratios(real, s_)
            bs = []
            starts = real["start"].unique()
            for _ in range(300):
                pick = rng.choice(starts, len(starts))
                rs = pd.concat([real[real["start"] == i] for i in pick]); ss = pd.concat([s_[s_["start"] == i] for i in pick])
                bs.append(ratios(rs, ss))
            B = pd.DataFrame(bs)
            row = {"product": p, "model": name, "sessions": len(starts),
                   "real_warn_counts": {k: int(real[f"warn_{k}"].sum()) for k in det.REGISTRY}}
            for k, v in r0.items():
                lo, hi = np.nanpercentile(B[k], [5, 95]) if B[k].notna().any() else (np.nan, np.nan)
                row[k] = f"{v:.2f} ({lo:.2f}~{hi:.2f})"
            keys = ["G1", "G3"] + [f"G2_{k}" for k in det.REGISTRY if np.isfinite(r0[f"G2_{k}"])]
            row["pass"] = all(0.5 <= r0[k] <= 2 for k in keys)
            sg = [(q, "replay" if mdl == "실측" else "sim", grp, z) for q, mdl, grp, z in segs if q == p and mdl in ("실측", name)]
            row["disc"] = disc_all([(grp, kind, z) for _, kind, grp, z in sg]) if len({x[2] for x in sg}) >= 2 else np.nan
            out.append(row)
    t = pd.DataFrame(out)
    t.to_csv(OUT / "gate.csv", index=False)
    pd.set_option("display.width", 300)
    print("[최종 판정] 비율 (세션 부트스트랩 90%), CN7 = 외삽, RG3 = 10/21~23"); print(t.to_string(index=False))


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else "all"
    if step in ("pretrain", "all"):
        pretrain()
    if step in ("select", "all"):
        select()
    if step in ("finetune", "all"):
        finetune()
    if step in ("gate", "all"):
        gate()
