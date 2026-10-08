"""월드 모델 v10: v9 + 유지 확률의 문맥 사전값. python -m src.world.v10 [train|select|all]

v9b 결과 (2026-10-07, 처음 보는 설비 보류 흐름): 흔들림 1.26, 급변 1.43, 순변화 1.10 (기준 안), 구분 점수 0.30 (미통과).
  구분 원인 (특징 중요도): 생성은 변화 0 비율이 낮고(예: 형체 시간 0.44 vs 0.76) 변화 자기상관이 더 음수(−0.44 vs −0.12)
  → 처음 보는 흐름에서 '같은 값 유지'를 너무 적게 하고 한 칸 움직였다 돌아오는 깜빡임을 만듦
설계 (결과 보기 전 고정): 유지 로짓 = logit(clip(문맥 변화 0 비율, 0.02, 0.98)) + 학습된 보정  (경험적 베이즈식 사전값)
  나머지(구조, 학습 6,000회·DaD 2,000회 이후, 선택 후보·점수·보류 흐름 표본, 설정값 유지 규칙)는 v9b와 같음
결과: outputs/world/v10/
"""
import sys

import torch

from . import v9
from .model import D, OUT as WOUT


class WorldV10(v9.WorldV9):
    def forward(self, x, h=None):
        (logit, mu, ls, stay, ev, mu_e, ls_e), h = super().forward(x, h)
        z0 = x[..., 3 * D + 2:4 * D + 2].clamp(0.02, 0.98)
        stay = stay + torch.log(z0 / (1 - z0))
        return (logit, mu, ls, stay, ev, mu_e, ls_e), h


v9.WorldV9 = WorldV10
v9.OUT = WOUT / "v10"
v9.HOLD_CONST = True

def split_select():
    """선택 편향 제거 (2026-10-07, 결과 보기 전 고정): 보류 흐름 14개를 흐름 단위로 무작위 반분(seed 42).
    A 절반의 세션(최대 40)에서 같은 후보·점수로 체크포인트 선택 → B 절반의 세션(최대 40)에서 판정. 둘 다 v9.evaluate, 설정값 유지 규칙 적용."""
    import numpy as np
    import pandas as pd
    from . import v4, v8
    rng = np.random.default_rng(v9.SEED)
    df = pd.read_parquet(WOUT / "shots.parquet", columns=["stream", "session", "split", "gap_s"] + v9.ZC)
    va = df[df["split"] == "val"]
    d = va.groupby(["stream", "session"])[v9.ZC].diff().abs().to_numpy(); d[d >= 50] = np.nan
    dthr = np.nanquantile(d, 0.999, axis=0)
    streams = sorted(va["stream"].unique())
    A = set(rng.choice(streams, len(streams) // 2, replace=False))
    res = v4.stream_res()
    out = {}
    for half, keep in (("A", lambda s: s in A), ("B", lambda s: s not in A)):
        S = v8.session_starts(va[va["stream"].map(keep)])
        S = [S[i] for i in rng.choice(len(S), min(40, len(S)), replace=False)]
        for s in S:
            s["r"] = res[s["stream"]]
        out[half] = S
    rows = []
    for it in v9.CAND:
        r = {"half": "A(선택)", "iter": it, **v9.evaluate(out["A"], v9.load9(it), rng, dthr)}
        rows.append(r); print(r, flush=True)
    t = pd.DataFrame(rows)
    best = int(t.loc[t["score"].idxmin(), "iter"])
    rb = {"half": "B(판정)", "iter": best, **v9.evaluate(out["B"], v9.load9(best), rng, dthr)}
    print("B 판정:", rb, flush=True)
    pd.concat([t, pd.DataFrame([rb])]).to_csv(v9.OUT / "split_select.csv", index=False)
    print("A 흐름:", sorted(A))


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else "all"
    if step == "split":
        split_select()
    if step in ("train", "all"):
        v9.train()
    if step in ("select", "all"):
        v9.select()
