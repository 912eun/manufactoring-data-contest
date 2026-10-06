"""시뮬레이터 정비와 현실성 기준 검사. python -m bench.sim gate

문제 (2026-10-04 발견): 월드 모델(잔차형)의 자유 실행이 300샷 동안 무작위 보행처럼 떠내려가
  주입 없는 상태에서도 경고가 많아 고장 주입 시험이 안 됨 (world/pipeline_v3.py, world/inject_real.py).

후보 시뮬레이터 (2026-10-07, 결과 보기 전 고정)
  free     : 기존 자유 실행 (월드 모델 v3_base_s42 = 표준편차 하한 0.02z, 검증 NLL 최소 체크포인트)
  anchored : 같은 모델 + 세션 기준점으로의 되돌림. z_t = z_{t-1} + Δ_model − κ·(z_{t-1} − a)
             a = 시작 32샷(실측)의 변수별 중앙값, κ = 1 − φ, φ = 실제 CN7·RG3 학습 구간(10/16 이전) 세션에서
             '세션 중앙값 대비 편차'의 AR(1) 계수 (변수별, 라벨 미사용). 되돌림 세기는 데이터에서 정하고 손으로 조정하지 않음
  anchored_q (수정 1회, 2026-10-07 첫 결과 확인 후): anchored + 생성 원값을 실측 기록 해상도로 반올림.
             첫 결과에서 speed_rule 경고율이 4~8배였고, 실측은 해상도 단위로 끊긴 값인데 생성은 연속값이라서로 판단.
             해상도는 데이터에서 정한 값(world.data.resolution)이고 라벨은 쓰지 않음. 이 이상 수정하지 않음
  replay   : 실측 세션을 그대로 재생 (폴백·기준). 생성 모델이 아님
시작점: CN7·RG3 학습 구간 세션 중 132샷 이상. 앞 32샷 실측 → 이어서 실측 길이만큼(최대 300샷) 생성, 시작점마다 5회
현실성 기준 (주입 없음, 제품별, 생성 구간 vs 같은 시작점의 실측 이어짐)
  G1 흔들림 : 사이클 변수의 구간 안 robust SD(MAD×1.4826, z) 비율의 변수 중앙값
  G2 경고율 : 탐지 모델 경고율 비율 (AE·iforest·speed_rule 각각, 실측 경고율이 0이면 '판정 불가')
  G3 급변율 : 사이클 변수 중 하나라도 |Δz| > 실제 검증 흐름 99.9% 분위수인 샷 비율의 비율
  통과 = G1·G3·G2(판정 가능한 모델 전부)가 모두 0.5~2배. 통과한 생성 시뮬레이터를 시험장으로 채택,
  둘 다 안 되면 replay(실측 재생 + 주입)를 쓰고 '생성 시뮬레이터 아님'을 한계로 적는다.
결과: outputs/bench/sim_gate.csv, sim_gate_detail.csv
"""
import sys

import numpy as np
import pandas as pd
import torch

from src.config import FEATS, OUT_DIR, SEED
from world.data import TEST_START, resolution
from world.explore import CYC
from world.factors import _best
from world.model import D, OUT as WOUT
from . import detectors as det

OUT = OUT_DIR / "bench"
ZC = [f"z_{c}" for c in FEATS]
HIST, HOR, REPS, MIN_LEN = 32, 300, 5, 132
SIM_TAG = "v3_base_s42"


# ---------------------------------------------------------------- 데이터
def ours() -> pd.DataFrame:
    df = pd.read_parquet(WOUT / "shots.parquet", columns=["stream", "session", "split", "ts", "gap_s", "lot", "y", "reason"] + FEATS + ZC)
    f = pd.read_parquet(WOUT / "factors.parquet", columns=["rh"])
    df = pd.concat([df, f], axis=1)
    df = df[df["stream"].str.startswith("OURS")].copy()
    df["product"] = df["stream"].str.split(" / ").str[1]
    return df.reset_index(drop=True)


def z_stats(df) -> dict:
    """z → 원값: z × 척도 + 중앙값 (world.data와 같은 계산: 10/16 이전 기준)."""
    st = {}
    for p, g in df.groupby("product"):
        R = g.loc[g["ts"] < TEST_START, FEATS].to_numpy(float)
        med = np.median(R, 0)
        res = np.array([resolution(R[:, j]) for j in range(D)])
        st[p] = (med, np.maximum(np.median(np.abs(R - med), 0) * 1.4826, res), res)
    return st


def jump_thr() -> np.ndarray:
    v = pd.read_parquet(WOUT / "shots.parquet", columns=["stream", "session", "split"] + ZC)
    v = v[v["split"] == "val"]
    d = v.groupby(["stream", "session"])[ZC].diff().abs().to_numpy()
    d[d >= 50] = np.nan
    return np.nanquantile(d, 0.999, axis=0)


def kappa(df) -> np.ndarray:
    """변수별 되돌림 세기 κ = 1 − φ (세션 중앙값 대비 편차의 AR(1), 학습 구간 세션 ≥ 64샷)."""
    num, den = np.zeros(D), np.zeros(D)
    for _, g in df[df["split"] == "train"].groupby(["product", "session"]):
        if len(g) < 64:
            continue
        z = g[ZC].to_numpy(float)
        d = z - np.nanmedian(z, 0)
        a, b = d[:-1], d[1:]
        ok = np.isfinite(a) & np.isfinite(b)
        num += np.where(ok, a * b, 0).sum(0); den += np.where(ok, a * a, 0).sum(0)
    phi = np.clip(num / np.maximum(den, 1e-9), 0, 1)
    return 1 - phi


def starts(df):
    out = []
    for (p, ss), g in df[df["split"] == "train"].groupby(["product", "session"], sort=False):
        if len(g) < MIN_LEN:
            continue
        g = g.iloc[:HIST + HOR]
        z = g[ZC].to_numpy(np.float32)
        out.append({"product": p, "z": np.nan_to_num(z), "m": ~np.isnan(z),
                    "gap": np.log1p(np.nan_to_num(g["gap_s"].to_numpy(np.float32), nan=0).clip(0, 1800)) / 7})
    return out


# ---------------------------------------------------------------- 생성
class Simulator:
    def __init__(self, kind: str, kap: np.ndarray | None = None):
        self.kind, self.kap = kind, kap
        if kind != "replay":
            self.model, self.it, _ = _best(SIM_TAG, [])

    @torch.no_grad()
    def run(self, s, n, rng):
        """실측 앞 HIST샷 + n샷 생성 → z (HIST+n, D)."""
        if self.kind == "replay":
            return s["z"][:HIST + n].copy()
        z0, m0 = s["z"][:HIST], s["m"][:HIST]
        st = np.zeros((HIST, 1), np.float32); st[0] = 1
        x = np.concatenate([z0, (~m0).astype(np.float32), s["gap"][:HIST, None], st], 1).astype(np.float32)
        _, _, _, h = self.model(torch.tensor(x[None]))
        last, prev = torch.tensor(x[None, -1:]), z0[-1].copy()
        gap, msk = float(np.median(s["gap"][1:HIST])), m0[-1]
        anchor = np.median(z0, 0)
        Z = [*z0]
        for _ in range(n):
            logit, mu, ls, h = self.model(last, h)
            w = torch.softmax(logit[0, 0], -1).numpy()
            k = rng.choice(len(w), p=w)
            z = mu[0, 0, k].numpy() + ls[0, 0, k].exp().numpy() * rng.normal(size=D)
            if self.kind.startswith("anchored"):
                z = z - self.kap * (prev - anchor)
            z = np.where(msk, z, 0).clip(-50, 50).astype(np.float32)
            Z.append(z); prev = z
            last = torch.tensor(np.concatenate([z, (~msk).astype(np.float32), [gap, 0.0]]).astype(np.float32)[None, None])
        return np.array(Z, np.float32)


def to_raw(z, stats, prod, quantize=False) -> pd.DataFrame:
    med, scale, res = stats[prod]
    raw = z * scale + med
    if quantize:
        raw = np.round(raw / res) * res
    return pd.DataFrame(raw, columns=FEATS)


def quantize_z(z, stats, prod):
    """생성 z를 실측 기록 해상도로 반올림한 뒤 다시 z (anchored_q)."""
    med, scale, _ = stats[prod]
    return ((to_raw(z, stats, prod, True).to_numpy() - med) / scale).astype(np.float32)


def seg_stats(z, m, raw, dets, dthr):
    """생성(또는 실측 이어짐) 구간 HIST: 의 G1·G2·G3 원재료."""
    seg, mm = z[HIST:], m[HIST:]
    cz = np.where(mm[:, CYC], seg[:, CYC], np.nan)
    spread = np.nanmedian(np.abs(cz - np.nanmedian(cz, 0)), 0) * 1.4826
    dz = np.abs(np.diff(z[HIST - 1:, CYC], axis=0))
    jump = ((dz > dthr[CYC]) & mm[:, CYC]).any(1)
    sess = np.zeros(len(raw), int)
    warn = {n: np.nan_to_num(d.score(raw, sess)[HIST:] > d.thr) for n, d in dets.items()}
    return spread, jump, warn


def gate():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    df = ours(); stats = z_stats(df); dthr = jump_thr(); kap = kappa(df)
    print("κ (사이클 변수):", {FEATS[i]: round(float(kap[i]), 3) for i in CYC})
    S = starts(df)
    print("시작 세션:", pd.Series([s["product"] for s in S]).value_counts().to_dict())
    dets = {p: {n: det.load(n, p) for n in det.REGISTRY} for p in ("CN7", "RG3")}
    sims = {k: Simulator(k, kap) for k in ("replay", "free", "anchored", "anchored_q")}
    rows = []
    for si, s in enumerate(S):
        n = min(HOR, len(s["z"]) - HIST)
        m = np.repeat(s["m"][HIST - 1:HIST], HIST + n, 0)
        for kind, sim in sims.items():
            for r in range(1 if kind == "replay" else REPS):
                z = sim.run(s, n, rng)
                if kind == "anchored_q":
                    z[HIST:] = quantize_z(z, stats, s["product"])[HIST:]
                mm = s["m"][:HIST + n] if kind == "replay" else m
                sp, jp, wn = seg_stats(z, mm, to_raw(z, stats, s["product"]), dets[s["product"]], dthr)
                rows.append({"start": si, "product": s["product"], "sim": kind, "rep": r, "n": n, "jump": jp.mean(),
                             **{f"spread_{FEATS[CYC[j]]}": v for j, v in enumerate(sp)},
                             **{f"warn_{k}": v.mean() for k, v in wn.items()}})
        print(f"  {si + 1}/{len(S)}", end="\r", flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "sim_gate_detail.csv", index=False)
    spc = [c for c in d if c.startswith("spread_")]
    res = []
    for p, g in d.groupby("product"):
        w = lambda x, c: np.average(x[c], weights=x["n"])
        real = g[g["sim"] == "replay"]
        for kind in ("free", "anchored", "anchored_q"):
            s_ = g[g["sim"] == kind]
            sp_ratio = (s_[spc].median() / real[spc].median().replace(0, np.nan)).median()
            row = {"product": p, "sim": kind, "G1_spread_ratio": sp_ratio, "G3_jump_ratio": w(s_, "jump") / w(real, "jump"),
                   "real_jump_%": 100 * w(real, "jump")}
            for k in det.REGISTRY:
                rw = w(real, f"warn_{k}")
                row[f"real_warn_{k}_%"] = 100 * rw
                row[f"G2_{k}_ratio"] = w(s_, f"warn_{k}") / rw if rw > 0 else np.nan
            ratios = [row["G1_spread_ratio"], row["G3_jump_ratio"]] + [row[f"G2_{k}_ratio"] for k in det.REGISTRY if np.isfinite(row[f"G2_{k}_ratio"])]
            row["pass"] = all(0.5 <= r <= 2 for r in ratios)
            res.append(row)
    t = pd.DataFrame(res)
    t.to_csv(OUT / "sim_gate.csv", index=False)
    pd.set_option("display.width", 250)
    print("\n[현실성 기준] 생성/실측 비율, 통과 = 모두 0.5~2"); print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    if "gate" in sys.argv:
        gate()
