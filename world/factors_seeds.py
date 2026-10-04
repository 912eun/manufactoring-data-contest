"""T1 보강: 학습 시드 변동을 반영한 W(기상) 검정. python -m world.factors_seeds
T1에서 기본 모델 급변 AUC가 시드에 따라 0.41/0.62로 흔들려, 세션 부트스트랩만으로는 부족했다.
기본·W를 시드 42·43·44로 맞추고 같은 시드끼리 AUC·NLL 차이를 본다.
판정 (실행 전 고정): 세 시드 모두에서 W가 AUC와 NLL 둘 다 기본보다 좋을 때만 '정보 있음'.
결과: outputs/world/factor_t1_seeds.csv
"""
import pandas as pd

from .explore import best_model, calib
from .factors import GROUPS, _auc, _best, jump_scores
from .model import OUT, load_sessions, train


def main():
    _, dthr, _ = calib(best_model())
    rows = []
    for seed in (42, 43, 44):
        for name, extra in (("base", None), ("W", GROUPS["W"])):
            tag = {("base", 42): "base_s42", ("base", 43): "base_s43", ("W", 42): "W"}.get((name, seed), f"{name}_s{seed}")
            if not (OUT / "variants" / tag / "train_log.csv").exists():
                train(iters=1000, extra=extra, tag=tag, seed=seed)
            m, it, nll = _best(tag, extra)
            rows.append({"seed": seed, "model": name, "val_nll_var": nll, "jump_auc": _auc(jump_scores(m, load_sessions("val", extra), dthr))})
    t = pd.DataFrame(rows).pivot(index="seed", columns="model")
    t[("diff", "auc")] = t[("jump_auc", "W")] - t[("jump_auc", "base")]
    t[("diff", "nll_gain")] = t[("val_nll_var", "base")] - t[("val_nll_var", "W")]
    ok = (t[("diff", "auc")] > 0).all() and (t[("diff", "nll_gain")] > 0).all()
    t.to_csv(OUT / "factor_t1_seeds.csv")
    print(t.round(4).to_string())
    print("판정:", "정보 있음" if ok else "정보 없음 (시드에 따라 갈림)")


if __name__ == "__main__":
    main()
