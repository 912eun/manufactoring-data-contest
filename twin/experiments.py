"""디지털 트윈 실험: python -m twin.experiments [e1|e2|e4rule]

E1 정책 비교 : 같은 하루들(공통 난수)에 정책만 바꿔 실행. 공정 가정은 학습용 무작위화 범위(RAND_TRAIN)에서 하루마다 추출
E2 조건 실험 : 정비 없이(검사만 무작위) 조건 하나씩 바꿔 불량률이 어떻게 변하는지. 그리고 07 파이프라인에서의 변화
E4 규칙 정책 탐색: 규칙 파라미터를 무작위 탐색 → RAND_TRAIN에서 비용 최소 → RAND_TEST(범위 밖, 더 빠른 막힘·잦은 이상)에서 평가
모든 결과는 sim.py의 가정(방향은 문헌, 크기는 가정)에서 나온 것이다.
결과: outputs/twin/{e1_policies, e2_conditions, e4_rule_search}.csv
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np
import pandas as pd

from src.config import OUT_DIR
from .policy import run_day
from .sim import RAND_TEST, RAND_TRAIN, Params, generate_day, sample_params

OUT = OUT_DIR / "twin"
POLICIES = {
    "P0 검사 없음": {},
    "P1 무작위 5%": dict(r_rand=0.05),
    "P2 급변 경보 + 무작위 1%": dict(thr=6, r_rand=0.01),
    "P3 07 파이프라인": dict(thr=6, r_rand=0.01, startup_n=30, retro_n=10, clean_k=2, clean_win=200),
    "P4 07 + 추가 센서": dict(thr=6, r_rand=0.01, startup_n=30, retro_n=10, clean_k=2, clean_win=200, vent_thr=1.1, dew_thr=0.5),
    "P5 정기 청소 + 무작위 5%": dict(r_rand=0.05, clean_every=600),
}


def _days(seed: int, n: int, ranges) -> list:
    rng = np.random.default_rng(seed)
    return [generate_day(rng, sample_params(rng, ranges)) for _ in range(n)]


def _eval_chunk(args):
    seed, n, ranges, pols = args
    days = _days(seed, n, ranges)
    rows = []
    for name, pol in pols.items():
        for k, d in enumerate(days):
            r = run_day(d, pol, np.random.default_rng(seed * 1000 + k))
            rows.append({"policy": name, "day": f"{seed}_{k}", **{a: b for a, b in r.items() if not a.startswith("_")}})
    return rows


def evaluate(pols: dict, ranges, n_days=300, seed0=0, workers=8) -> pd.DataFrame:
    chunks = [(seed0 + i, n_days // workers, ranges, pols) for i in range(workers)]
    with ProcessPoolExecutor(workers) as ex:
        rows = [r for part in ex.map(_eval_chunk, chunks) for r in part]
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("policy", sort=False)
    s = pd.DataFrame({
        "불량/1000샷": 1000 * g["defects"].sum() / g["shots"].sum(),
        "유출/1000샷": 1000 * g["escaped"].sum() / g["shots"].sum(),
        "검사율%": 100 * g["inspected"].sum() / g["shots"].sum(),
        "검출률%": 100 * (1 - g["escaped"].sum() / g["defects"].sum()),
        "가스 검출%": 100 * g["found_gas"].sum() / g["n_gas"].sum(),
        "벤트미성형 검출%": 100 * g["found_short_vent"].sum() / g["n_short_vent"].sum(),
        "급변미성형 검출%": 100 * g["found_short_machine"].sum() / g["n_short_machine"].sum(),
        "초기불량 검출%": 100 * g["found_startup"].sum() / g["n_startup"].sum(),
        "청소/일": g["cleans"].mean(), "비용/일": g["cost"].mean(),
        "비용 95%CI": g["cost"].apply(lambda c: f"{c.mean() - 1.96 * c.std() / np.sqrt(len(c)):.0f}~{c.mean() + 1.96 * c.std() / np.sqrt(len(c)):.0f}"),
    })
    return s


def e1() -> None:
    df = evaluate(POLICIES, RAND_TRAIN)
    df.to_csv(OUT / "e1_policies_raw.csv", index=False)
    s = summarize(df)
    s.to_csv(OUT / "e1_policies.csv")
    pd.set_option("display.width", 250)
    print(s.round(1).to_string())


E2_GRID = {
    "vent_rate": [2e-4, 4e-4, 6e-4, 9e-4, 1.4e-3],
    "ep_v0": [0.6, 0.7, 0.8, 0.9, 1.0],
    "moist_rate": [0, 1 / 8000, 1 / 4000, 1 / 2000, 1 / 1000],
    "a_rate": [0, 1 / 5000, 1 / 2500, 1 / 1200, 1 / 600],
    "speed_offset": [-2, -1, 0, 1, 2],
    "temp_offset": [-2, -1, 0, 1, 2],
    "vent_init_max": [0.0, 0.3, 0.6, 0.9, 1.2],
}


def _e2_point(args):
    name, val, seed = args
    p = replace(Params(), **{name: val})
    rng = np.random.default_rng(seed)
    days = [generate_day(rng, p) for _ in range(40)]
    out = {"param": name, "value": val}
    for tag, pol in (("무작위5%", POLICIES["P1 무작위 5%"]), ("07", POLICIES["P3 07 파이프라인"])):
        rs = [run_day(d, pol, np.random.default_rng(k)) for k, d in enumerate(days)]
        shots = sum(r["shots"] for r in rs)
        out[f"{tag} 불량/1000"] = 1000 * sum(r["defects"] for r in rs) / shots
        out[f"{tag} 가스/1000"] = 1000 * sum(r["n_gas"] for r in rs) / shots
        out[f"{tag} 미성형/1000"] = 1000 * sum(r["n_short_vent"] + r["n_short_machine"] for r in rs) / shots
        out[f"{tag} 유출/1000"] = 1000 * sum(r["escaped"] for r in rs) / shots
    return out


def e2() -> None:
    args = [(k, v, 7) for k, vs in E2_GRID.items() for v in vs]
    with ProcessPoolExecutor(8) as ex:
        rows = list(ex.map(_e2_point, args))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "e2_conditions.csv", index=False)
    pd.set_option("display.width", 250)
    print(df.round(2).to_string(index=False))




# ---------------------------------------------------------------- E4 규칙 정책 탐색
def _rand_rule(rng, sensors: bool) -> dict:
    pol = dict(thr=float(rng.choice([4, 5, 6, 8, 10, 15, np.inf])), r_rand=float(rng.choice([0, .005, .01, .02, .05])),
               startup_n=int(rng.choice([0, 15, 30, 60])), retro_n=int(rng.choice([0, 5, 10])),
               clean_k=int(rng.choice([0, 1, 2, 3])), clean_win=int(rng.choice([100, 200, 400])),
               clean_every=int(rng.choice([0, 300, 600, 1000, 1500])))
    if sensors:
        pol.update(vent_thr=float(rng.uniform(0.8, 1.5)), dew_thr=float(rng.uniform(0.3, 0.9)))
    return pol


def _score_rules(args):
    rules, seed, n, ranges = args
    days = _days(seed, n, ranges)
    return [[run_day(d, pol, np.random.default_rng(k))["cost"] for k, d in enumerate(days)] for pol in rules]


def e4rule(n_cand=150, n_days=64) -> None:
    rng = np.random.default_rng(11)
    res = []
    for sensors in (False, True):
        cands = [_rand_rule(rng, sensors) for _ in range(n_cand)]
        cands.append(POLICIES["P4 07 + 추가 센서"] if sensors else POLICIES["P3 07 파이프라인"])
        with ProcessPoolExecutor(8) as ex:
            parts = list(ex.map(_score_rules, [(cands, 100 + i, n_days // 8, RAND_TRAIN) for i in range(8)]))
        cost = np.concatenate([np.array(p) for p in parts], axis=1).mean(1)
        best = cands[int(np.argmin(cost))]
        print(f"[센서 {'있음' if sensors else '없음'}] 학습 비용 최소 {cost.min():.0f} (07 기본 {cost[-1]:.0f}) → {best}")
        res.append((sensors, best))
    pols = {"규칙 최적 (센서 없음)": res[0][1], "규칙 최적 (센서)": res[1][1],
            "P3 07 파이프라인": POLICIES["P3 07 파이프라인"], "P4 07 + 추가 센서": POLICIES["P4 07 + 추가 센서"],
            "P5 정기 청소 + 무작위 5%": POLICIES["P5 정기 청소 + 무작위 5%"], "P1 무작위 5%": POLICIES["P1 무작위 5%"]}
    out = []
    for tag, ranges, seed in (("학습 범위 (새 날들)", RAND_TRAIN, 500), ("범위 밖 (더 빠른 막힘·잦은 이상)", RAND_TEST, 900)):
        s = summarize(evaluate(pols, ranges, n_days=200, seed0=seed))
        s.insert(0, "평가", tag)
        out.append(s)
    out = pd.concat(out)
    out.to_csv(OUT / "e4_rule_search.csv")
    pd.Series({"best_no_sensor": res[0][1], "best_sensor": res[1][1]}).to_json(OUT / "e4_best_rules.json")
    pd.set_option("display.width", 250)
    print(out[["평가", "불량/1000샷", "유출/1000샷", "검사율%", "검출률%", "청소/일", "비용/일", "비용 95%CI"]].round(1).to_string())


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    {"e1": e1, "e2": e2, "e4rule": e4rule}[sys.argv[1] if len(sys.argv) > 1 else "e1"]()
