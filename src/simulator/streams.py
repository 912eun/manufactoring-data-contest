"""월드 모델 시험장 공용 도우미: CN7·RG3 흐름, z ↔ 원값 변환, 급변 임계.
사용처: src.simulator.testbed, src.simulator.testbed_recall, src.simulator.sim_dataset, bench.detectors(FinalAESim), world.jumps2, world.v5
"""
import numpy as np
import pandas as pd

from src.config import FEATS, OUT_DIR
from src.world.data import TEST_START, resolution
from src.world.explore import CYC  # noqa: F401  (world.jumps2가 bench.sim.CYC로 사용)
from src.world.model import D, OUT as WOUT

OUT = OUT_DIR / "simulator"
ZC = [f"z_{c}" for c in FEATS]
HIST = 32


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
