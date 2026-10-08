"""센서 설치 효과의 가정 민감도. python -m src.simulator.sensor_sensitivity

배경: bench.sim_model에서 캐비티 압력만 Recall@10%를 +17~31%p 올렸고 벤트 가스·이슬점은 0 근처. 이 결과가 센서 반응 모델
  (twin.sim.sensors: 벤트 가스 = 막힘 V + 0.5·에피소드 + 0.08ε, 이슬점 = 건조 이상 + 0.15ε, 캐비티 = −1·에피소드 끝 3샷 − 1.5·설비 급변 + 0.1ε)
  의 가정에 얼마나 좌우되는지 확인한다.
설정 (2026-10-07, 실행 전 고정)
  센서값 재구성: 저장된 관측값에서 성분을 되돌림 (에피소드 = 벤트 가스 − V > 0.25, 에피소드 끝 = 캐비티 + 1.5·급변 < −0.5,
               잡음 = 나머지 / 잡음 SD; 되돌린 잡음 평균 0.00, SD 1.00 확인). 같은 성분·같은 잡음 난수로 조건만 바꿔 다시 만든다
  조건 (센서마다 하나씩, 나머지 입력은 F1 = 공정값 24 + 맥락 4)
    S1 잡음 ×1·2·4·8 (신호 대 잡음비 1 ~ 1/8; 트리 모델은 척도에 불변이라 잡음 배율만 의미가 있음)
    S2 반응 시점 (캐비티) : 에피소드 끝 3샷만(기준) → 에피소드 전체에서 −1 (가스가 갇히는 동안 내내 반응한다고 볼 때)
    S3 반응 성분 (벤트 가스) : 막힘 + 에피소드(기준) → 에피소드만 (샷마다 캐비티 가스를 재는 센서), 막힘만 (벤트 막힘만 재는 센서)
    S4 특징 처리 : 원값 + 같은 세션 직전 50샷 중앙값 대비 변화량 (현장에서 그대로 할 수 있는 전처리, 기준 반응·잡음 ×1)
  모델·지표: bench.sim_model과 같음 (CatBoost 고정 하이퍼파라미터, 학습 200일 → 못 본 세트 검증 60일, Recall@10%, F1 대비 짝 부트스트랩 95%)
결과: outputs/simulator/sim_model/sensor_sensitivity.csv
"""
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

from src.config import FEATS, OUT_DIR, SEED
from .sim_model import CTX, DATA, NB, OUT, daily_found

F1 = FEATS + CTX


def components(d):
    V = d["hid_vent"].to_numpy()
    r = d["sens_vent_gas"].to_numpy() - V
    ep = (r > 0.25).astype(float)
    c = d["sens_cavity"].to_numpy() + 1.5 * d["hid_a_event"].to_numpy()
    tail = (c < -0.5).astype(float)
    # 에피소드 전체 구간: 벤트 가스로 되돌린 에피소드 표시 (끝 3샷 포함)
    return {"V": V, "ep": ep, "tail": tail, "a": d["hid_a_event"].to_numpy().astype(float), "m": d["hid_moist"].to_numpy().astype(float),
            "e0": (r - 0.5 * ep) / 0.08, "e1": (d["sens_dew"].to_numpy() - d["hid_moist"].to_numpy()) / 0.15, "e2": (c + tail) / 0.1}


def sensor(C, kind, noise=1.0, variant="base"):
    if kind == "vent_gas":
        sig = {"base": C["V"] + 0.5 * C["ep"], "episode_only": 0.5 * C["ep"], "clog_only": C["V"]}[variant]
        return sig + noise * 0.08 * C["e0"]
    if kind == "dew":
        return C["m"] + noise * 0.15 * C["e1"]
    sig = {"base": -1.0 * C["tail"], "whole_episode": -1.0 * C["ep"]}[variant] - 1.5 * C["a"]
    return sig + noise * 0.1 * C["e2"]


def add_dev(df, col):
    g = df.groupby(["day", "session"])[col]
    df[col + "_dev"] = df[col] - g.transform(lambda x: x.shift(1).rolling(50, min_periods=5).median()).fillna(df[col])
    return df


CONDS = ([(k, n, "base", False) for k in ("vent_gas", "dew", "cavity") for n in (1, 2, 4, 8)]
         + [("cavity", 1, "whole_episode", False), ("vent_gas", 1, "episode_only", False), ("vent_gas", 1, "clog_only", False)]
         + [(k, 1, "base", True) for k in ("vent_gas", "dew", "cavity")])


def fit_score(tr, va, cols):
    m = CatBoostClassifier(depth=4, iterations=300, learning_rate=0.05, l2_leaf_reg=10, boosting_type="Ordered",
                           random_seed=SEED, verbose=False, thread_count=8, allow_writing_files=False)
    m.fit(tr[cols], tr["defect"])
    return m.predict_proba(va[cols])[:, 1]


def main():
    rng = np.random.default_rng(SEED)
    rows = []
    for prod in ("CN7", "RG3"):
        tr = pd.read_parquet(DATA / f"{prod}_train.parquet")
        va = pd.read_parquet(DATA / f"{prod}_val.parquet")
        Ct, Cv = components(tr), components(va)
        base = daily_found(va, fit_score(tr, va, F1), 0.10)
        for kind, noise, variant, dev in CONDS:
            tr["_s"], va["_s"] = sensor(Ct, kind, noise, variant), sensor(Cv, kind, noise, variant)
            cols = F1 + ["_s"]
            if dev:
                tr, va = add_dev(tr, "_s"), add_dev(va, "_s")
                cols = cols + ["_s_dev"]
            a = daily_found(va, fit_score(tr, va, cols), 0.10)
            diff = lambda ix: (a[ix, 0].sum() - base[ix, 0].sum()) / base[ix, 1].sum()
            bs = [diff(rng.integers(len(a), size=len(a))) for _ in range(NB)]
            r = {"product": prod, "sensor": kind, "noise_x": noise, "response": variant, "dev_feature": dev,
                 "Recall@10%": a[:, 0].sum() / a[:, 1].sum(), "F1 대비": diff(np.arange(len(a))),
                 "95% 하한": np.percentile(bs, 2.5), "95% 상한": np.percentile(bs, 97.5)}
            rows.append(r); print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "sensor_sensitivity.csv", index=False)
    pd.set_option("display.width", 250)
    print(T.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
