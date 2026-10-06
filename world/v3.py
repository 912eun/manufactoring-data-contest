"""월드 모델 v3 (시뮬레이터): 표준편차 하한 0.02z + 생산지시 교체 후 경과(O)·기상(W) 입력. python -m world.v3

비교 (2026-10-04, 결과 보기 전 고정): base / O / O+W × seed 42·43·44, 같은 절차(≤1,000회, 200회마다 체크포인트, 검증 평균 NLL 최소 선택)
판정: 같은 시드끼리 비교해 세 시드 모두에서 NLL과 급변 AUC가 base보다 좋을 때만 채택
      (급변 = 변수별 |Δz| > 실제 검증 99.9%, 검증 흐름 14개)
결과: outputs/world/variants/v3_*, outputs/world/v3_compare.csv
"""
import pandas as pd

from .explore import best_model, calib
from .factors import GROUPS, _auc, _best, jump_scores
from .model import OUT, load_sessions, train

VARIANTS = {"base": None, "O": GROUPS["O"], "OW": GROUPS["O"] + GROUPS["W"]}


def main():
    _, dthr, _ = calib(best_model())
    rows = []
    for seed in (42, 43, 44):
        for name, extra in VARIANTS.items():
            tag = f"v3_{name}_s{seed}"
            if not (OUT / "variants" / tag / "model.pt").exists():
                train(iters=1000, extra=extra, tag=tag, seed=seed)
            m, it, nll = _best(tag, extra)
            auc = _auc(jump_scores(m, load_sessions("val", extra), dthr))
            rows.append({"seed": seed, "model": name, "best_iter": it, "val_nll_var": nll, "jump_auc": auc})
            print(f"  {tag}: iter {it}, NLL {nll:.4f}, 급변 AUC {auc:.3f}", flush=True)
    t = pd.DataFrame(rows).pivot(index="seed", columns="model", values=["val_nll_var", "jump_auc"])
    verdict = {}
    for name in ("O", "OW"):
        t[("nll_gain", name)] = t[("val_nll_var", "base")] - t[("val_nll_var", name)]
        t[("auc_gain", name)] = t[("jump_auc", name)] - t[("jump_auc", "base")]
        verdict[name] = bool((t[("nll_gain", name)] > 0).all() and (t[("auc_gain", name)] > 0).all())
    t.to_csv(OUT / "v3_compare.csv")
    print(t.round(4).to_string())
    print("판정:", {k: ("채택" if v else "미채택") for k, v in verdict.items()})


if __name__ == "__main__":
    main()
