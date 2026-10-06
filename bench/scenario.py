"""불량 시나리오와 검사 정책 (순수 numpy·pandas, torch 없음). bench.twin과 대시보드(app/)가 같이 쓴다. 설정 근거는 bench/twin.py."""
import numpy as np
import pandas as pd

from src.config import FEATS
from twin.sim import A_SHIFT

MIX = {"A": 0.08, "startup": 0.10, "hidden": 0.82}
RR_H, RR_O, ORDER_N, RAND_K = 1.30, 3.0, 50, 0.02
RATES, SEEDS = (0.005, 0.01, 0.02), 20
# 가정 민감도 (결과 1차 확인 후 추가, 2026-10-07): 이득이 생산지시 교체 규칙에서 나오므로 그 가정을 약하게/없게 한 시나리오
#   base = (RR_h 1.30, RR_o 3.0, 초기형 있음) / weak = (1.30, 1.5, 있음) / none = (1.0, 1.0, 초기형 없음 → 숨은형으로 재배분)
SCENARIOS = {"base": (1.30, 3.0, True), "weak": (1.30, 1.5, True), "none": (1.0, 1.0, False)}
SHIFT = np.array([A_SHIFT.get(c, 0.0) for c in FEATS])


def simulate_defects(g, rate, rng, rr_h=RR_H, rr_o=RR_O, startup=True):
    """한 제품 흐름에 불량 시나리오. 반환: 유형 배열('' = 양품), A형 주입 (위치, 길이, 크기) 목록."""
    n = len(g)
    typ = np.array([""] * n, dtype=object)
    w = rr_h ** g["rh"].to_numpy() * np.where(g["after_order"], rr_o, 1.0)
    # 숨은형: 1~5샷 묶음
    n_hid = rng.poisson(rate * n * (MIX["hidden"] + (0 if startup else MIX["startup"])) / 3.0)
    for i in rng.choice(n, n_hid, p=w / w.sum()):
        typ[i:i + rng.integers(1, 6)] = "hidden"
    # 초기형: 교체 후 50샷 안
    idx = np.where(g["after_order"])[0]
    if len(idx) and startup:
        typ[rng.choice(idx, min(len(idx), rng.poisson(rate * n * MIX["startup"])), replace=False)] = "startup"
    # A형: 1~3샷 급변
    injections = []
    for i in rng.choice(n, rng.poisson(rate * n * MIX["A"] / 2.0), replace=False):
        L = int(rng.integers(1, 4))
        injections.append((int(i), L, float(rng.lognormal(0, 0.5))))
        typ[i:i + L] = "A"
    return typ, injections


def score_with_injections(g, d, injections):
    """주입이 있는 세션만 다시 계산한 탐지 점수."""
    X = g[FEATS].copy()
    for i, L, sc in injections:
        X.iloc[i:i + L] += sc * SHIFT
    s = d.base.copy()
    for ss in {g["session"].iat[i] for i, _, _ in injections}:
        ix = np.where(g["session"].to_numpy() == ss)[0]
        s[ix] = d.score(X.iloc[ix], np.zeros(len(ix), int))
    return s


def after_order_mask(g: pd.DataFrame, n_after: int = ORDER_N) -> np.ndarray:
    """제품 흐름(시간순)에서 생산지시(lot)가 바뀐 뒤 n_after샷."""
    new = g["lot"].ne(g["lot"].shift()) & g["lot"].shift().notna()
    f = np.zeros(len(g), bool)
    for i in np.where(new)[0]:
        f[i:i + n_after] = True
    return f


def policies(g, warn, rng, rand_k=RAND_K, rr_h=RR_H):
    n = len(g)
    alarm = np.zeros(n, bool)
    for i in np.where(warn)[0]:
        alarm[i:i + 3] = True
    p1 = alarm
    p2 = p1 | g["after_order"].to_numpy()
    rest = ~p2
    p3 = p2 | (rest & (rng.random(n) < rand_k * rr_h ** g["rh"].to_numpy()))
    p0 = rng.random(n) < p3.mean()
    return {"P0 무작위(같은 검사량)": p0, "P1 경고": p1, "P2 경고+교체후50": p2, "P3 P2+습도가중 무작위": p3}


