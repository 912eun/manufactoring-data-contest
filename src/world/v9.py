"""월드 모델 v9: 흐름별 정규화(RevIN) + 문맥 입력 + 학습·생성 조건 일치. python -m src.world.v9 [train|select|eval56|all]

v8 결과 (2026-10-07): 처음 보는 설비(보류 흐름 40세션)에서 흔들림 10~14배, 순변화 45~52배 → 새 흐름의 잡음 크기에 적응 못 함.
사용자 방침 (2026-10-07): 우리 두 제품 데이터는 한계가 있으니 그것만으로 만들거나 검증하지 않는다 → 학습·선택·판정은 다른 설비·다른 회사 데이터로.

설계 (결과 보기 전 고정)
  흐름별 정규화 (RevIN: Kim et al., ICLR 2022): 64샷 구간의 앞 32샷(문맥)으로 변수별 중심 c = 중앙값, 척도 s = max(MAD×1.4826, 해상도 r).
    입력·목표·기준값·해상도를 (· − c)/s 로 바꿔 학습, 생성 뒤 되돌림. → 흐름마다 다른 잡음 크기에 자동 적응
  문맥 입력: 문맥 32샷의 변수별 변화 0 비율, 변화 자기상관(lag 1) (2 × 24). 구간 안에서 고정
  학습·생성 조건 일치: 손실은 뒤 32샷 예측에만 (생성도 실측 32샷 뒤에 시작). DaD: 마지막 16샷은 생성 입력 (v7과 같음)
  구조: v7과 같음 (유지/이동 2상태, 변수별 5성분 이산화 혼합, 급변 레짐, 이동 기준값). 입력 차원만 5 × 24 + 2
  학습: 다른 설비 train 흐름(81개, CN7·RG3 제외) 6,000회, Adam 1e-3, 배치 256, 400회마다 체크포인트
  선택: 다른 설비 보류 흐름(val 14개) 세션 40개(v8과 같은 표본), 후보 = 2,000·3,000·4,000·5,000·6,000회, 점수 = v8과 같음
  판정 (통과 기준): 같은 보류 흐름에서 선택 모델의 흔들림·급변·순변화 비율 모두 0.5~2, 구분 점수 < 0.2
    → 선택과 판정에 같은 보류 흐름을 쓰므로, 추가로 KAMP #56(다른 회사·설비, 학습·선택에 미사용)에서 같은 지표를 '독립 판정'으로 보고
  KAMP #56 변수 대응 (12개): Cycle_Time, Barrel_Temp_Z1~Z4 → 배럴 1~4, Hopper_Temp, Injection_Peak_Press → 최대 사출압력,
    Max_Injection_Rate → 최대 사출속도, VP_Press → 절환 압력, VP_Time → 충전 시간, Plasticizing_Time, Plasticizing_End_Position → 계량 위치,
    Plasticizing_RPM → 평균 스크류 RPM, Minimum_Cushion → 쿠션. 나머지는 결측. 세션 = No_Shot이 0으로 되돌아가는 지점, 간격 = 사이클 시간
결과 (2026-10-07): 보류 흐름에서 4,800회 선택 → 흔들림 1.07, 급변 1.66, 순변화 1.78 (모두 기준 안, v8은 10~14·0.3·45~52), 구분 점수 0.32 (> 0.2 미통과)
  KAMP #56: 급변 362배, 순변화 2,799배, 구분 0.5. 원인 = 실측에서 전혀 안 변하는 설정값 변수(VP_Time 2.00, Plasticizing_RPM)를 모델이 가끔 한 칸씩 움직임
사후 수정 v9b (KAMP #56 결과를 본 뒤, 재학습 없음): 문맥 32샷 동안 한 번도 안 변한 변수는 설정값으로 보고 생성 중 유지 (HOLD_CONST).
  → v9b의 KAMP #56 결과는 독립 판정이 아님. 판정 근거는 보류 흐름
결과: outputs/world/v9/
"""
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.config import FEATS, SEED, data_file
from . import v4, v5, v7, v8
from .model import D, DEV, EPS, OUT_SD, OUT as WOUT

OUT = WOUT / "v9"
ZC = [f"z_{c}" for c in FEATS]
K, H, L, CTX, BATCH = 5, 128, 64, 32, 256
ITERS, EVERY, CAND = 6000, 400, (2000, 2800, 4000, 4800, 6000)   # 3,000·5,000은 저장 간격(400)에 없어 가장 가까운 앞 지점으로 (선택 실행 전 수정)
IN = 5 * D + 2
HOLD_CONST = False   # v9b: 문맥에서 한 번도 안 변한 변수 유지


# ---------------------------------------------------------------- 정규화·문맥
def norm_ctx(z, m, r):
    """문맥 32샷 → 중심 c, 척도 s, 문맥 특징 (변화 0 비율, 변화 자기상관). 벡터화 (2026-10-07, 속도 문제로 같은 계산을 다시 씀)."""
    zc, mc = z[:CTX], m[:CTX]
    zz = np.where(mc, zc, np.nan)
    with np.errstate(all="ignore"):
        c = np.nan_to_num(np.nanmedian(zz, 0))
        s = np.maximum(np.nan_to_num(np.nanmedian(np.abs(zz - c), 0)) * 1.4826, r)
        dz = np.diff(zc, axis=0)
        zero = (np.abs(dz) < r / 2).mean(0)
        a, b = dz[1:] - dz[1:].mean(0), dz[:-1] - dz[:-1].mean(0)
        ac = (a * b).sum(0) / np.sqrt((a * a).sum(0) * (b * b).sum(0))
    return c.astype(np.float32), s.astype(np.float32), np.concatenate([zero, np.nan_to_num(ac)]).astype(np.float32)


def fast_anchors(z, m):
    """v5.anchors와 같은 값 (직전 32샷 이동 중앙값, 결측 제외), 슬라이딩 윈도로 벡터화."""
    zz = np.where(m, z, np.nan)
    pad = np.vstack([np.full((v5.ANCH - 1, z.shape[1]), np.nan), zz])
    w = np.lib.stride_tricks.sliding_window_view(pad, v5.ANCH, axis=0)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return np.nan_to_num(np.nanmedian(w, -1)).astype(np.float32)


def build(z, m, gap, start, r):
    """한 구간(길이 ≥ CTX+1)을 정규화된 입력으로: x (T, IN), 목표 z_n, 해상도 r_n."""
    c, s, ctx = norm_ctx(z, m, r)
    zn = np.where(m, (z - c) / s, 0).astype(np.float32)
    a = fast_anchors(zn, m)
    x = np.concatenate([zn, (~m).astype(np.float32), gap, start, a, np.repeat(ctx[None], len(z), 0)], 1).astype(np.float32)
    return x, zn, (r / s).astype(np.float32), (c, s)


class WorldV9(v7.WorldV7):
    def __init__(self):
        super().__init__()
        self.base.gru = nn.GRU(IN, H, num_layers=2, batch_first=True)


def load_seqs(res, keep):
    df = pd.read_parquet(WOUT / "shots.parquet", columns=["stream", "session", "split", "ts", "gap_s"] + ZC)
    df = df[keep(df)]
    out = []
    for (st, _), g in df.groupby(["stream", "session"], sort=False):
        if len(g) >= CTX + 8:
            z = g[ZC].to_numpy(np.float32); m = ~np.isnan(z)
            gap = np.log1p(np.nan_to_num(g["gap_s"].to_numpy(np.float32), nan=0).clip(0, 1800))[:, None] / 7
            out.append((np.nan_to_num(z), m, gap, res[st]))
    return out


def batch(seqs, rng):
    xs, ys, ms, rs = [], [], [], []
    w = np.array([len(s[0]) for s in seqs], float)
    for i in rng.choice(len(seqs), BATCH, p=w / w.sum()):
        z, m, gap, r = seqs[i]
        a0 = rng.integers(0, max(1, len(z) - L - 1))
        z, m, gap = z[a0:a0 + L + 1], m[a0:a0 + L + 1], gap[a0:a0 + L + 1]
        start = np.zeros((len(z), 1), np.float32); start[0] = float(a0 == 0)
        x, zn, rn, _ = build(z, m, gap, start, r)
        pad = L + 1 - len(z)
        xs.append(np.pad(x[:-1], ((0, pad), (0, 0)))); ys.append(np.pad(zn[1:], ((0, pad), (0, 0))))
        mm = m[1:].copy(); mm[:CTX - 1] = False                         # 손실은 문맥 뒤 예측에만
        ms.append(np.pad(mm, ((0, pad), (0, 0)))); rs.append(np.pad(np.repeat(rn[None], len(z) - 1, 0), ((0, pad), (0, 0)), constant_values=1))
    x, y, m, r = [torch.tensor(np.stack(v).astype(np.float32)) for v in (xs, ys, ms, rs)]
    prev = x[..., :D].clone()
    noise = (torch.rand_like(prev) < v5.NOISE_P).float() * torch.sign(torch.randn_like(prev)) * r
    x[..., :D] = x[..., :D] + noise * (x[..., D:2 * D] == 0)
    return x, y, m, r, prev


def dad_loss(model, x, y, m, r, gen, half=48):
    out, h = model(x[:, :half])
    msk = (x[:, 0, D:2 * D] == 0).float()
    ctx = x[:, 0, 3 * D + 2:]
    hist = list(x[:, :half, :D].unbind(1))
    zp = v7.sample(out, hist[-1], msk, gen).detach()
    tot, cnt = 0.0, 0.0
    for t in range(half, x.shape[1]):
        a = torch.stack(hist[-v5.ANCH + 1:] + [zp], 1).median(1).values
        inp = torch.cat([zp, x[:, t, D:2 * D + 2], a, ctx], -1).unsqueeze(1)
        out, h = model(inp, h)
        l = v7.nll(out, zp.unsqueeze(1), y[:, t:t + 1], m[:, t:t + 1], r[:, t:t + 1])
        tot = tot + l.sum(); cnt += m[:, t].sum()
        hist.append(zp); zp = v7.sample(out, zp, msk, gen).detach()
    return tot / cnt.clamp_min(1)


_SEQS = None


def _init_worker():
    global _SEQS
    _SEQS = load_seqs(v4.stream_res(), lambda df: (df["split"] == "train") & ~df["stream"].str.startswith("OURS"))


def _make_batch(seed):
    return batch(_SEQS, np.random.default_rng(seed))


def batches(n, workers=6):
    """배치 생성을 별도 프로세스로 미리 만들어 GPU 학습과 겹침 (시드 = SEED·1,000,003 + 반복 번호, 재현 가능)."""
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(workers, initializer=_init_worker) as ex:
        yield from ex.map(_make_batch, (SEED * 1_000_003 + i for i in range(1, n + 1)), chunksize=4)


def train():
    (OUT / "ckpt").mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    gen = torch.Generator(device=DEV); gen.manual_seed(SEED)
    print("학습 데이터: 다른 설비 train 흐름만 (CN7·RG3 제외)", flush=True)
    model = WorldV9().to(DEV)
    opt = torch.optim.Adam(model.parameters(), 1e-3)
    log, t0, run = [], time.time(), []
    for it, b in enumerate(batches(ITERS), start=1):
        x, y, m, r, prev = (t.to(DEV) for t in b)
        out, _ = model(x)
        loss = (v7.nll(out, prev, y, m, r)).sum() / m.sum().clamp_min(1)
        if it > 2000:                                                   # DaD는 기본 동역학을 배운 뒤 (v7과 같은 순서)
            B = v7.DAD_B
            loss = loss + dad_loss(model, x[:B], y[:B], m[:B], r[:B], gen)
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        run.append(loss.item())
        if it % EVERY == 0:
            log.append({"iter": it, "min": round((time.time() - t0) / 60, 1), "train_loss": float(np.mean(run))}); run = []
            pd.DataFrame(log).to_csv(OUT / "train_log.csv", index=False)
            print(log[-1], flush=True)
            torch.save({"model": model.state_dict(), "it": it}, OUT / "ckpt" / f"iter_{it}.pt")


def load9(it):
    m = WorldV9(); m.load_state_dict(torch.load(OUT / "ckpt" / f"iter_{it}.pt", weights_only=False, map_location="cpu")["model"]); m.eval()
    return m


@torch.no_grad()
def rollout(model, s, n, rng):
    """s: {'z','m','gap','r'} (실측 z 단위). 앞 32샷 문맥 → n샷 생성 → z 단위로 되돌림."""
    gen = torch.Generator(); gen.manual_seed(int(rng.integers(1 << 31)))
    z0, m0, g0 = s["z"][:CTX], s["m"][:CTX], s["gap"][:CTX, None]
    st = np.zeros((CTX, 1), np.float32); st[0] = 1
    x, zn, rn, (c, sc) = build(z0, m0, g0, st, s["r"])
    out, h = model(torch.tensor(x[None]))
    msk = torch.tensor(m0[-1:].astype(np.float32))
    ctx = torch.tensor(x[0, 3 * D + 2:])
    gap = float(np.median(g0[1:]))
    Z = [torch.tensor(v) for v in zn]
    zp = v7.sample(out, Z[-1][None], msk, gen)[0]
    for _ in range(n):
        Z.append(zp)
        a = torch.stack(Z[-v5.ANCH:]).median(0).values
        inp = torch.cat([zp, 1 - msk[0], torch.tensor([gap, 0.0]), a, ctx]).float()[None, None]
        out, h = model(inp, h)
        zp = v7.sample(out, zp[None], msk, gen)[0]
    Zn = torch.stack(Z).numpy()
    if HOLD_CONST:
        const = (np.abs(np.diff(z0, axis=0)) < s["r"] / 2).all(0)
        Zn[CTX:, const] = Zn[CTX - 1, const]
    return np.where(m0[-1], Zn * sc + c, 0).astype(np.float32)


def evaluate(S, model, rng, dthr, reps=2):
    from src.simulator.streams import CYC
    R, G, segs = [], [], []
    for s in S:
        n = len(s["z"]) - CTX
        mm = np.repeat(s["m"][CTX - 1:CTX], CTX + n, 0)
        R.append(v8.long_stats(s["z"], s["m"], dthr, CYC)); segs.append((s["stream"], "replay", s["z"][CTX:, CYC]))
        for _ in range(reps):
            z = rollout(model, s, n, rng)
            z = np.round(z / s["r"]) * s["r"]                         # 기록 해상도 (z 단위)
            G.append(v8.long_stats(z, mm, dthr, CYC)); segs.append((s["stream"], "sim", z[CTX:, CYC]))
    sp_r, sp_g = np.nanmedian([r[0] for r in R], 0), np.nanmedian([g[0] for g in G], 0)
    g1 = float(np.nanmedian(sp_g / np.where(sp_r > 0, sp_r, np.nan)))
    g3 = np.mean([g[1] for g in G]) / max(np.mean([r[1] for r in R]), 1e-6)
    net = float(np.median([g[2] for g in G]) / max(np.median([r[2] for r in R]), 1e-6))
    dsc = v8.disc_all(segs)
    return {"G1": g1, "G3": float(g3), "net_ratio": net, "disc": dsc,
            "score": abs(np.log(g1)) + abs(np.log(max(g3, 1e-3))) + abs(np.log(max(net, 1e-3))) + 2 * dsc,
            "pass": all(0.5 <= v <= 2 for v in (g1, g3, net)) and dsc < 0.2}


def val_starts(rng):
    df = pd.read_parquet(WOUT / "shots.parquet", columns=["stream", "session", "split", "gap_s"] + ZC)
    va = df[df["split"] == "val"]
    d = va.groupby(["stream", "session"])[ZC].diff().abs().to_numpy(); d[d >= 50] = np.nan
    dthr = np.nanquantile(d, 0.999, axis=0)
    S = v8.session_starts(va)
    S = [S[i] for i in rng.choice(len(S), min(40, len(S)), replace=False)]   # v8과 같은 표본 (같은 시드·순서)
    res = v4.stream_res()
    for s in S:
        s["r"] = res[s["stream"]]
    return S, dthr


def select():
    rng = np.random.default_rng(SEED)
    S, dthr = val_starts(rng)
    rows = []
    for it in CAND:
        r = {"iter": it, **evaluate(S, load9(it), rng, dthr)}
        rows.append(r); print(r, flush=True)
    t = pd.DataFrame(rows); t.to_csv(OUT / "select.csv", index=False)
    print("선택:", int(t.loc[t["score"].idxmin(), "iter"]))


MAP56 = {"Cycle_Time": "Cycle_Time", "Barrel_Temp_Z1": "Barrel_Temperature_1", "Barrel_Temp_Z2": "Barrel_Temperature_2",
         "Barrel_Temp_Z3": "Barrel_Temperature_3", "Barrel_Temp_Z4": "Barrel_Temperature_4", "Hopper_Temp": "Hopper_Temperature",
         "Injection_Peak_Press": "Max_Injection_Pressure", "Max_Injection_Rate": "Max_Injection_Speed", "VP_Press": "Max_Switch_Over_Pressure",
         "VP_Time": "Filling_Time", "Plasticizing_Time": "Plasticizing_Time", "Plasticizing_End_Position": "Plasticizing_Position",
         "Plasticizing_RPM": "Average_Screw_RPM", "Minimum_Cushion": "Cushion_Position"}


def starts56(rng, n_max=40):
    k = pd.read_csv(data_file("external/kamp56/data/InjectionMolding_Raw_Data.csv"))
    k["sess"] = (k["No_Shot"].diff() < 0).cumsum()
    Z = np.full((len(k), D), np.nan, np.float32)
    for a, b in MAP56.items():
        Z[:, FEATS.index(b)] = k[a].to_numpy(np.float32)
    med = np.nanmedian(Z, 0); res = np.array([v4.resolution(Z[:, j]) if np.isfinite(Z[:, j]).any() else 1.0 for j in range(D)])
    mad = np.maximum(np.nanmedian(np.abs(Z - med), 0) * 1.4826, res)
    Zz = np.clip((Z - med) / mad, -50, 50)
    rz = np.nan_to_num(res / mad, nan=1.0).astype(np.float32)
    gap = np.log1p(np.clip(k["Cycle_Time"].to_numpy(np.float32), 0, 1800))[:, None] / 7
    S, dd = [], []
    for ss, idx in k.groupby("sess").indices.items():
        if len(idx) < 92:
            continue
        for a0 in range(0, len(idx) - 92 + 1, 332):                     # 긴 세션은 332샷씩 잘라 여러 시작점
            ix = idx[a0:a0 + 332]
            z = Zz[ix]; m = np.isfinite(z)
            S.append({"stream": f"k56/{ss}", "z": np.nan_to_num(z), "m": m, "gap": gap[ix, 0], "r": rz})
            dd.append(np.abs(np.diff(np.nan_to_num(z), axis=0)))
    dthr = np.nanquantile(np.vstack(dd), 0.999, axis=0)
    S = [S[i] for i in rng.choice(len(S), min(n_max, len(S)), replace=False)]
    return S, dthr


def eval56():
    rng = np.random.default_rng(SEED)
    it = int(pd.read_csv(OUT / "select.csv").sort_values("score").iloc[0]["iter"])
    S, dthr = starts56(rng)
    print(f"KAMP #56 시작점 {len(S)}개, 모델 iter {it}", flush=True)
    r = {"iter": it, **evaluate(S, load9(it), rng, dthr)}
    pd.DataFrame([r]).to_csv(OUT / "eval56.csv", index=False)
    print("[독립 판정: KAMP #56]", r)


def v9b():
    """설정값 유지 규칙으로 보류 흐름(선택 모델)과 KAMP #56을 다시 판정."""
    global HOLD_CONST
    HOLD_CONST = True
    rng = np.random.default_rng(SEED)
    it = int(pd.read_csv(OUT / "select.csv").sort_values("score").iloc[0]["iter"])
    S, dthr = val_starts(rng)
    rv = {"set": "보류 흐름", "iter": it, **evaluate(S, load9(it), rng, dthr)}
    S56, d56 = starts56(rng)
    rk = {"set": "KAMP #56 (사후 수정, 독립 아님)", "iter": it, **evaluate(S56, load9(it), rng, d56)}
    t = pd.DataFrame([rv, rk]); t.to_csv(OUT / "v9b.csv", index=False)
    print(t.to_string(index=False))


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else "all"
    if step == "v9b":
        v9b()
    if step in ("train", "all"):
        train()
    if step in ("select", "all"):
        select()
    if step in ("eval56", "all"):
        eval56()
