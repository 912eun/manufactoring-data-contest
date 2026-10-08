"""최종 순위 모델 해석: python run_shap.py   (먼저 run_final.py 실행)

오토인코더 이상 점수(ae_score = 재구성 오차)를 변수별 기여로 나눈다. 성능 근거가 아니라 "무엇을 보고 점수를 매기나" 해석용이다.
최종 모델은 제공 기간 전체로 학습했으므로 제공 기간 샷도 학습에 들어가 있다.

- SHAP: KernelExplainer(점수 함수 = ShotAE), 배경 = 학습 기준 holdout 샷(시간순 마지막 20%)의 k-means 30개 대표점, nsamples 기본값,
  표본 추출 seed 42 고정 (같은 입력이면 같은 SHAP 값).
- 재구성 오차 분해: 점수 = 변수별 (표준화된 입력 - 복원값)^2 의 평균이므로 변수별 항으로 정확히 나뉜다(seed 5개 평균).
  SHAP은 "어떤 입력이 점수를 올렸나", 분해는 "어떤 변수가 복원되지 않았나"다. 둘이 같은 변수를 가리키는지 비교한다.
- 입력 검문(run_final.gated_stream)을 똑같이 적용해 세팅 불일치 샷은 설명 대상과 생산 흐름에서 뺀다. 검문 전에는 외삽 CN7
  세팅 불일치 16샷(클램프 열림 위치 69.6)이 Clamp_Open_Position 하나로 점수 약 1,670을 받아 점수 상위를 차지했다(docs/08 5절).
- 설명 대상 (결과 보기 전에 고정)
    CN7: 보간 불량 14샷, 외삽 불량 6샷, 외삽 점수 상위 양품 20샷, 무작위 200샷(seed 42)
    RG3: 보간 불량 25샷, 외삽 불량 7샷, 무작위 200샷(seed 42)
결과: outputs/shap/{shap_<제품>.csv, recon_<제품>.csv, importance.csv, summary_<제품>.png}
"""
import numpy as np
import pandas as pd
import shap
import torch

from run_eval import load_shots
from src.autoencoder import ShotAE, reference_shots
from src.config import OUT_DIR, PRODUCTS
from run_final import gated_stream

OUT = OUT_DIR / "shap"
N_BG, N_RANDOM, SEED = 30, 200, 42


def recon_terms(m: ShotAE, Z: pd.DataFrame) -> np.ndarray:
    """변수별 재구성 오차 항 (seed 평균). 행 합 / 변수 수 = ae_score."""
    x = torch.tensor(m._x(Z))
    with torch.no_grad():
        return np.mean([((mm(x) - x) ** 2).numpy() for mm in m.models], axis=0)


def targets(p, shots, ext, stream):
    """설명할 샷 표: 생산 흐름의 공정값 + 설명 그룹."""
    lab, ex = shots[shots["product"] == p], ext[ext["product"] == p]
    rng = np.random.default_rng(SEED)
    pool = pd.concat([lab, ex])
    groups = [lab[lab["y"] == 1].assign(group="보간 불량"), ex[ex["y"] == 1].assign(group="외삽 불량"),
              pool.iloc[rng.choice(len(pool), N_RANDOM, replace=False)].assign(group="무작위")]
    t = pd.concat(groups, ignore_index=True)[["product", "ts", "y", "group"]]
    return t.merge(stream, on=["product", "ts"], how="left", validate="m:1")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    shots, ext = load_shots("labeled"), load_shots("external")
    stream, gate = gated_stream()
    gk = pd.MultiIndex.from_frame(gate[["product", "ts"]])
    shots = shots[~pd.MultiIndex.from_frame(shots[["product", "ts"]]).isin(gk)]
    ext = ext[~pd.MultiIndex.from_frame(ext[["product", "ts"]]).isin(gk)]
    provided = stream[stream["src"] != "external"]
    t_end = provided["ts"].max() + pd.Timedelta(seconds=1)
    imp = []
    for p in PRODUCTS:
        m = ShotAE.load(OUT_DIR / "final" / f"ae_rank_{p}.pt")
        cols = m.cols
        ref = reference_shots(provided, p, t_end, None)
        ho = ref.iloc[int(len(ref) * 0.8):]
        f = lambda a: m(pd.DataFrame(a, columns=cols))
        bg = shap.kmeans(ho[cols].to_numpy(float), N_BG)
        T = targets(p, shots, ext, stream)
        if p == "CN7":   # 외삽 점수 상위 양품 20샷 (오경보 후보)
            e = ext[(ext["product"] == p) & (ext["y"] == 0)][["product", "ts", "y"]].merge(stream, on=["product", "ts"])
            e = e.assign(s=m(e)).nlargest(20, "s")[["product", "ts", "y"]].assign(group="외삽 상위 양품")
            T = pd.concat([T, e.merge(stream, on=["product", "ts"])], ignore_index=True)
        X = T[cols].to_numpy(float)
        np.random.seed(SEED)   # KernelExplainer는 변수 조합을 numpy 전역 난수로 뽑는다. 고정하지 않으면 실행마다 셋째 자리가 바뀜
        sv = shap.KernelExplainer(f, bg).shap_values(X, silent=True)
        rc = recon_terms(m, T) / len(cols)
        meta = T[["product", "ts", "y", "group"]].assign(ae_score=m(T))
        pd.concat([meta, pd.DataFrame(sv, columns=cols)], axis=1).to_csv(OUT / f"shap_{p}.csv", index=False,
                                                                       encoding="utf-8-sig")
        pd.concat([meta, pd.DataFrame(rc, columns=cols)], axis=1).to_csv(OUT / f"recon_{p}.csv", index=False,
                                                                       encoding="utf-8-sig")
        for g, idx in T.groupby("group").groups.items():
            i = T.index.get_indexer(idx)
            for c_i, c in enumerate(cols):
                imp.append(dict(product=p, group=g, n=len(i), feature=c, mean_abs_shap=np.abs(sv[i, c_i]).mean(),
                                mean_shap=sv[i, c_i].mean(), mean_recon=rc[i, c_i].mean()))
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            r = (T["group"] == "무작위").to_numpy()
            shap.summary_plot(sv[r], X[r], feature_names=cols, show=False, max_display=15)
            plt.title(f"{p} ranking model SHAP (random {r.sum()} shots)")
            plt.tight_layout()
            plt.savefig(OUT / f"summary_{p}.png", dpi=150)
            plt.close()
        except Exception as err:  # 그림은 보조
            print("그림 저장 실패:", err)
        print(p, "완료", len(T), "샷", flush=True)
    imp = pd.DataFrame(imp)
    imp.to_csv(OUT / "importance.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    for (p, g), d in imp.groupby(["product", "group"], sort=False):
        top = d.sort_values("mean_abs_shap", ascending=False).head(5)
        rtop = d.sort_values("mean_recon", ascending=False).head(3)["feature"].tolist()
        print(f"\n[{p} / {g} / {d['n'].iloc[0]}샷] SHAP 상위:",
              ", ".join(f"{r.feature}({r.mean_abs_shap:.3g}, {'+' if r.mean_shap > 0 else '-'})" for r in top.itertuples()),
              "| 재구성 오차 상위:", ", ".join(rtop))


if __name__ == "__main__":
    main()
