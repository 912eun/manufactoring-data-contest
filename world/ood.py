"""월드 모델의 다른 회사 독립 판정: scatimdata (Bogedale et al. 2023, Polymers 15(4):978, CC BY 4.0). python -m world.ood [모델 버전]

설정 (2026-10-07, scatimdata 결과를 보기 전 고정)
  데이터: dataset1·dataset3의 사이클별 공정값 (연속 사이클 1,167·1,332개, 사이클 약 55~58초). 학습·선택에 미사용
  변수 대응 (13개): cycle_time → Cycle_Time, maximaler_spritzdruck → Max_Injection_Pressure, umschaltspritzdruck → Max_Switch_Over_Pressure,
    einspritzzeit → Injection_Time, massepolster → Cushion_Position, dosierzeit → Plasticizing_Time, zylinderheizzone_1~6 → Barrel_Temperature_1~6,
    werkzeugheizkreis_1 → Mold_Temperature_3, staudruck_ist → Average_Back_Pressure. 나머지 결측
  세션: cycle_counter가 5개 넘게 끊기는 곳 또는 사이클 시간 0(정지). 5개 이하 끊김은 기록 누락으로 보고 이어 붙임 (결과 보기 전 수정) / 시작점: 세션을 332샷씩 잘라(최소 92샷) 데이터셋별 최대 20개
  지표: world.v9.evaluate와 같음 (흔들림·급변·순변화 비율, 구분 점수), 통과 기준도 같음 (0.5~2, 구분 < 0.2). 설정값 유지 규칙 적용
결과: outputs/world/<버전>/ood_scatim.csv
"""
import sys

import numpy as np
import pandas as pd

from src.config import FEATS, SEED, data_file
from .model import D

MAP = {"cycle_time": "Cycle_Time", "maximaler_spritzdruck": "Max_Injection_Pressure", "umschaltspritzdruck": "Max_Switch_Over_Pressure",
       "einspritzzeit": "Injection_Time", "massepolster": "Cushion_Position", "dosierzeit": "Plasticizing_Time",
       **{f"zylinderheizzone_{i}": f"Barrel_Temperature_{i}" for i in range(1, 7)}, "werkzeugheizkreis_1": "Mold_Temperature_3",
       "staudruck_ist": "Average_Back_Pressure"}


def starts_scatim(rng, per_set=20):
    from . import v4
    S, dd = [], []
    for k in (1, 3):
        d = pd.read_csv(data_file(f"external/scatimdata/dataset{k}/ds{k}_scalar_and_quality.csv"), decimal=",")
        Z = np.full((len(d), D), np.nan, np.float32)
        for a, b in MAP.items():
            Z[:, FEATS.index(b)] = d[a].to_numpy(np.float32)
        med = np.nanmedian(Z, 0)
        res = np.array([v4.resolution(Z[:, j]) if np.isfinite(Z[:, j]).any() else 1.0 for j in range(D)])
        mad = np.maximum(np.nanmedian(np.abs(Z - med), 0) * 1.4826, res)
        Zz = np.clip((Z - med) / mad, -50, 50)
        rz = np.nan_to_num(res / mad, nan=1.0).astype(np.float32)
        brk = (d["cycle_counter"].diff() > 6) | d["cycle_counter"].diff().isna() | (d["cycle_time"] <= 0)
        sess = brk.cumsum().to_numpy()
        gap = np.log1p(np.clip(d["cycle_time"].to_numpy(np.float32), 0, 1800)) / 7
        cand = []
        for s in np.unique(sess):
            idx = np.where(sess == s)[0]
            for a0 in range(0, len(idx) - 92 + 1, 332):
                ix = idx[a0:a0 + 332]
                z = Zz[ix]; m = np.isfinite(z)
                cand.append({"stream": f"scatim{k}/{s}/{a0}", "z": np.nan_to_num(z), "m": m, "gap": gap[ix], "r": rz})
                dd.append(np.abs(np.diff(np.nan_to_num(z), axis=0)))
        S += [cand[i] for i in rng.choice(len(cand), min(per_set, len(cand)), replace=False)]
    dthr = np.nanquantile(np.vstack(dd), 0.999, axis=0)
    return S, dthr


def main(ver="v10"):
    import importlib
    import pandas as pd
    mod = importlib.import_module(f"world.{ver}")                       # v10을 불러오면 v9 모듈이 v10 설정으로 바뀜
    from . import v9
    v9.HOLD_CONST = True
    rng = np.random.default_rng(SEED)
    it = int(pd.read_csv(v9.OUT / "select.csv").sort_values("score").iloc[0]["iter"])
    S, dthr = starts_scatim(rng)
    print(f"scatimdata 시작점 {len(S)}개, 모델 {ver} iter {it}", flush=True)
    r = {"set": "scatimdata (다른 회사, 독립)", "model": ver, "iter": it, **v9.evaluate(S, v9.load9(it), rng, dthr)}
    pd.DataFrame([r]).to_csv(v9.OUT / "ood_scatim.csv", index=False)
    print(r)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "v10")
