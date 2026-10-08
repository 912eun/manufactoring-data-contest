"""평가 지표 (정의: docs/guide/EVALUATION_METRICS.md, 특히 §3 부록의 계산 규칙).

주 지표는 Recall@검사비율이다. 평가 블록(≈ 하루)마다 위험 점수 상위 k%를 검사한다고 보고,
찾은 불량 수를 블록끼리 합한 뒤 전체 불량 수로 나눈다. 단위는 샷이며, 동점은 무작위 선택의 기대값으로 처리한다.

예측 표(preds) 형식: 한 행 = (평가 fold, 샷). 필요한 열
    fold, order_idx(시간 순서), y(0/1), score(클수록 위험), event_id(불량 샷이면 사건 id, 아니면 "")
모델 비교 표(fold_metrics 결과)를 summarize()로 모으면 Recall@k, 95% CI, 사건 Recall, Lift, AP, AUROC, 순열 p가 나온다.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

BUDGETS = (0.10, 0.20, 0.50)


def inclusion_prob(score: np.ndarray, k: float) -> np.ndarray:
    """상위 k% 검사 시 각 샷이 검사될 확률. 동점 묶음은 남은 예산만큼 균등하게 나눈다 (예산이 소수여도 됨)."""
    score = np.asarray(score, float)
    budget = k * len(score)
    p = np.zeros(len(score))
    order = np.argsort(-score, kind="mergesort")
    s = score[order]
    used, i = 0.0, 0
    while i < len(s) and used < budget:
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        size = j - i + 1
        take = min(size, budget - used)
        p[order[i:j + 1]] = take / size
        used += take
        i = j + 1
    return p


def wilson(found: float, n: float, z: float = 1.96) -> tuple[float, float]:
    """비율 found/n의 Wilson 95% 신뢰구간. 샷을 독립으로 가정하므로 같은 사건 안 샷이 많으면 실제보다 좁다."""
    if n == 0:
        return (np.nan, np.nan)
    ph = found / n
    d = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / d
    h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def fold_metrics(te: pd.DataFrame, budgets=BUDGETS) -> dict:
    """평가 fold 하나(≈ 블록 하나)의 지표. AP·AUROC는 불량과 양품이 모두 있을 때만 계산."""
    y, s = te["y"].to_numpy(), te["score"].to_numpy()
    out = {"test_shots": len(te), "bad_shots": int(y.sum()),
           "events": te.loc[te["y"] == 1, "event_id"].nunique()}
    both = 0 < y.sum() < len(y)
    out["AP"] = average_precision_score(y, s) if both else np.nan
    out["AUROC"] = roc_auc_score(y, s) if both else np.nan
    for k in budgets:
        p = inclusion_prob(s, k)
        out[f"found@{k:.0%}"] = float((p * y).sum())
        out[f"fp_shots@{k:.0%}"] = float((p * (1 - y)).sum())
        # 사건 단위: 사건의 샷 중 하나라도 검사될 확률. 샷 Recall을 부풀리는 point adjustment가 아니라 별도 지표
        ev = te.assign(p=p)[te["y"] == 1].groupby("event_id")["p"].apply(lambda q: 1 - np.prod(1 - q))
        out[f"events_found@{k:.0%}"] = float(ev.sum())
    return out


def perm_pvalue(preds: pd.DataFrame, k: float) -> tuple[float, float]:
    """원형 순열 검정: fold 안에서 시간 순서대로 라벨을 원형으로 밀어 불량 덩어리 구조를 유지한 채 우연과 비교.
    점수는 고정하고 라벨만 움직이므로 재학습하지 않는다. 반환: (관측 찾은 수, p).

    무작위로 이동을 뽑지 않고 가능한 모든 이동을 계산한다(정확한 p, 난수 없음). fold마다 이동 n가지가 같은
    확률이고 fold끼리 독립이므로, fold별 "찾은 수" 분포를 합성곱으로 더해 귀무분포를 만든다.
    p = 귀무분포에서 관측값 이상이 나올 확률 (이동 0 = 관측 자체를 포함하므로 0이 되지 않는다)."""
    obs, null = 0.0, {0.0: 1.0}
    for _, te in preds.groupby("fold"):
        te = te.sort_values("order_idx")
        p, y = inclusion_prob(te["score"].to_numpy(), k), te["y"].to_numpy()
        obs += (p * y).sum()
        shifted = pd.Series([round(float((p * np.roll(y, s)).sum()), 9) for s in range(len(y))])
        dist = shifted.value_counts(normalize=True)
        conv = {}
        for a, pa in null.items():
            for b, pb in dist.items():
                key = round(a + b, 9)
                conv[key] = conv.get(key, 0.0) + pa * pb
        null = conv
    return obs, float(sum(pr for v, pr in null.items() if v >= obs - 1e-9))


def summarize(fold_df: pd.DataFrame, preds: pd.DataFrame, budgets=BUDGETS,
              perm_splits=("forward", "block_out")) -> pd.DataFrame:
    """fold별 지표를 (product, split, model)로 모은다. 불량이 있는 fold만 Recall 분모에 넣는다.

    fold_df: fold_metrics 결과에 product, split, fold, model 열을 붙인 표
    preds:   예측 표 (product, split, model, fold, order_idx, y, score)
    group5처럼 평가 샷이 시간상 흩어진 분할은 원형 순열이 의미 없어 perm p를 계산하지 않는다.
    순열 p는 정확 계산이라 난수를 쓰지 않는다. 그래서 같이 평가하는 모델 구성이 바뀌어도 다른 모델의 p는 그대로다.
    """
    rows = []
    for (prod, split, model), g in fold_df.groupby(["product", "split", "model"], sort=False):
        ev = g[g["bad_shots"] > 0]
        n_bad, n_ev = ev["bad_shots"].sum(), ev["events"].sum()
        row = {"product": prod, "split": split, "model": model,
               "eval_folds": len(ev), "bad_shots": int(n_bad), "events": int(n_ev),
               "AP_mean": ev["AP"].mean(), "AUROC_mean": ev["AUROC"].mean()}
        for k in budgets:
            f = ev[f"found@{k:.0%}"].sum()
            lo, hi = wilson(f, n_bad)
            row[f"recall@{k:.0%}"] = f / n_bad if n_bad else np.nan
            row[f"recall@{k:.0%}_CI"] = f"{lo:.2f}~{hi:.2f}"
            row[f"event_recall@{k:.0%}"] = ev[f"events_found@{k:.0%}"].sum() / n_ev if n_ev else np.nan
            row[f"lift@{k:.0%}"] = row[f"recall@{k:.0%}"] / k   # Lift = Recall ÷ k (불량률과 무관)
        if split in perm_splits:
            p = preds[(preds["product"] == prod) & (preds["split"] == split) & (preds["model"] == model)
                      & preds["fold"].isin(ev["fold"])]
            for k in (0.10, 0.20):
                _, row[f"perm_p@{k:.0%}"] = perm_pvalue(p, k)
        rows.append(row)
    return pd.DataFrame(rows)


# 판정 분할 (결과 보기 전 고정). CN7은 불량이 첫 블록에만 있어 forward로는 평가 불량이 없다.
JUDGE_SPLIT = {"CN7": "block_out", "RG3": "forward"}


def judge(summary: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    """summarize 결과에서 판정 분할 행만 골라 Recall@10% 순열 p < alpha로 판정한다.
    평가 불량이 0이면(지도학습이 학습 불량 0건으로 건너뛴 경우 포함) 판정보류. found는 동점 기대값이라 소수일 수 있다."""
    j = summary[[JUDGE_SPLIT.get(p) == s for p, s in zip(summary["product"], summary["split"])]].copy()
    j["found@10%"] = j["recall@10%"].fillna(0) * j["bad_shots"]
    j["판정"] = np.where(j["bad_shots"] == 0, "판정보류",
                        np.where(j["perm_p@10%"] < alpha, "신호 있음", "신호 없음"))
    return j[["product", "split", "model", "found@10%", "bad_shots", "events", "recall@10%", "recall@10%_CI",
              "perm_p@10%", "판정"]].reset_index(drop=True)


def adjusted_precision(recall: float, fpr: float, prevalence: float) -> float:
    """불량률 보정 Precision (EVALUATION_METRICS §3 ④): TPR·π / (TPR·π + FPR·(1−π)).

    라벨 구간은 불량이 몰린 부분만 잘라 불량률이 실제보다 높으므로, 라벨 구간 Precision은 낙관적이다.
    π에는 로트 ERR_FACT_QTY ÷ 로트 샷 수 같은 실제 불량률 추정치를 넣는다. Lift는 불량률과 무관하므로 보정하지 않는다.
    """
    num = recall * prevalence
    den = num + fpr * (1 - prevalence)
    return num / den if den > 0 else np.nan
