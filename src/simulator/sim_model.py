"""시뮬레이터 가상 데이터로 학습한 불량 예측 모델 + 센서 설치 효과. python -m src.simulator.sim_model

설정 (2026-10-07, 학습 전 고정)
  데이터 : src.simulator.sim_dataset 결과. 학습 = 학습용 메커니즘 세트 200일, 검증 = 학습에서 못 본 세트 60일 (제품별)
  모델   : CatBoost (팀 고정 하이퍼파라미터: depth 4, 300회, lr 0.05, l2 10, Ordered, seed 42), 제품별, 목표 = 아무 유형 불량
  입력 세트 (현장 관측 가능성 기준)
    F0 공정값       : 공정값 24
    F1 +맥락        : F0 + 재시작 후 경과 샷, 재시작 종류(생산지시 교체), 그날 습도 z, 세션 안 위치 (생산지시 기록·기상으로 현장에서 얻음)
    F2 +벤트가스    : F1 + 벤트 가스 압력 센서
    F3 +이슬점      : F1 + 건조기 이슬점 센서
    F4 +캐비티      : F1 + 캐비티 압력 센서
    F5 +센서 전부   : F1 + 세 센서
  비교   : 최종 AE(배포 설정, 실측 학습) 점수, 무작위(= k)
  지표   : 검증 하루마다 상위 k% 검사 Recall (k = 1·5·10·20%, src.metrics.inclusion_prob), 하루 부트스트랩 95%
           센서 효과 = F_k − F1의 Recall@10% 차이 (같은 하루 짝 부트스트랩 95%), 유형별 Recall@10%, F5 변수 중요도
결과: outputs/simulator/sim_model/{<제품>_<세트>.cbm, recall.csv, sensor_gain.csv, types.csv, importance.csv}
"""
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

from src.config import FEATS, OUT_DIR, SEED
from src.metrics import inclusion_prob
from .policies import TYPES, TYPE_KO

DATA, OUT = OUT_DIR / "simulator" / "sim_data", OUT_DIR / "simulator" / "sim_model"
CTX = ["since_restart", "restart_order", "rh_z", "pos"]
SETS = {"F0 공정값": FEATS, "F1 +맥락": FEATS + CTX, "F2 +벤트가스": FEATS + CTX + ["sens_vent_gas"],
        "F3 +이슬점": FEATS + CTX + ["sens_dew"], "F4 +캐비티": FEATS + CTX + ["sens_cavity"],
        "F5 +센서 전부": FEATS + CTX + ["sens_vent_gas", "sens_dew", "sens_cavity"]}
KS = (0.01, 0.05, 0.10, 0.20)
NB = 1000


def daily_found(va, score, k):
    """하루별 (검사에 든 불량 수, 불량 수, 유형별 검사에 든 수)."""
    out = []
    for _, g in va.assign(_s=score).groupby("day"):
        pi = inclusion_prob(g["_s"].to_numpy(), k)
        out.append([float((pi * g["defect"]).sum()), int(g["defect"].sum())] + [float((pi * g[f"type_{t}"]).sum()) for t in TYPES])
    return np.array(out)


def main():
    from src.simulator import detectors as det
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    rec, gain, types, imp = [], [], [], []
    for prod in ("CN7", "RG3"):
        tr = pd.read_parquet(DATA / f"{prod}_train.parquet")
        va = pd.read_parquet(DATA / f"{prod}_val.parquet")
        print(f"{prod}: 학습 {len(tr):,}샷 (불량 {tr['defect'].sum():,}), 검증 {len(va):,}샷 (불량 {va['defect'].sum():,})", flush=True)
        scores = {}
        for name, cols in SETS.items():
            m = CatBoostClassifier(depth=4, iterations=300, learning_rate=0.05, l2_leaf_reg=10, boosting_type="Ordered",
                                   random_seed=SEED, verbose=False, thread_count=8, allow_writing_files=False)
            m.fit(tr[cols], tr["defect"])
            m.save_model(str(OUT / f"{prod}_{name.split()[0]}.cbm"))
            scores[name] = m.predict_proba(va[cols])[:, 1]
            if name == "F5 +센서 전부":
                imp += [{"product": prod, "feature": c, "importance": v} for c, v in zip(cols, m.get_feature_importance())]
        ae = det.load("final_deploy", prod)
        sess = va["day"].to_numpy() * 10000 + va["session"].to_numpy()
        s_ae = ae.score(va[FEATS], sess)
        scores["최종 AE (실측 학습)"] = np.where(np.isfinite(s_ae), s_ae, -1e9)
        D = {}
        for name, sc in scores.items():
            for k in KS:
                a = daily_found(va, sc, k)
                D[(name, k)] = a
                bs = [a[i, 0].sum() / a[i, 1].sum() for i in (rng.integers(len(a), size=len(a)) for _ in range(NB))]
                rec.append({"product": prod, "model": name, "검사비율": k, "Recall": a[:, 0].sum() / a[:, 1].sum(),
                            "95% 하한": np.percentile(bs, 2.5), "95% 상한": np.percentile(bs, 97.5)})
            a = D[(name, 0.10)]
            n_t = va[[f"type_{t}" for t in TYPES]].sum().to_numpy()
            types.append({"product": prod, "model": name, **{TYPE_KO[t]: a[:, 2 + j].sum() / max(n_t[j], 1) for j, t in enumerate(TYPES)}})
        base = D[("F1 +맥락", 0.10)]
        for name in list(SETS)[2:] + ["F0 공정값"]:
            a = D[(name, 0.10)]
            diff = lambda ix: (a[ix, 0].sum() - base[ix, 0].sum()) / base[ix, 1].sum()
            bs = [diff(rng.integers(len(a), size=len(a))) for _ in range(NB)]
            gain.append({"product": prod, "비교": f"{name} − F1 +맥락", "Recall@10% 차이": diff(np.arange(len(a))),
                         "95% 하한": np.percentile(bs, 2.5), "95% 상한": np.percentile(bs, 97.5)})
    R, G, T, I = pd.DataFrame(rec), pd.DataFrame(gain), pd.DataFrame(types), pd.DataFrame(imp)
    R.to_csv(OUT / "recall.csv", index=False); G.to_csv(OUT / "sensor_gain.csv", index=False)
    T.to_csv(OUT / "types.csv", index=False); I.to_csv(OUT / "importance.csv", index=False)
    pd.set_option("display.width", 250)
    print("[검증(못 본 메커니즘 세트) Recall@검사비율]")
    print(R.pivot_table(index=["product", "model"], columns="검사비율", values="Recall", sort=False).round(3).to_string())
    print(R[R["검사비율"] == 0.10].round(3).to_string(index=False))
    print("[센서·맥락 효과: Recall@10% 차이, 같은 하루 짝 부트스트랩 95%]"); print(G.round(3).to_string(index=False))
    print("[유형별 Recall@10%]"); print(T.round(3).to_string(index=False))
    print("[F5 변수 중요도 상위 10]")
    for p, g in I.groupby("product"):
        print(p, g.sort_values("importance", ascending=False).head(10).round(1).to_dict("records"))


if __name__ == "__main__":
    main()
