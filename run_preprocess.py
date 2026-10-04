"""전처리 한 명령 진입점: python run_preprocess.py

1. P4 대회 파일 ↔ 원본 연결 검증
2. 라벨·외삽·미라벨 정제 (P1~P12) + 규칙 점검 (assert 실패 시 중단)
   라벨 = 대회 제공 라벨 파일에 원본을 붙인 것(제공 기간)만, 외삽셋 = 원본에만 있는 이후 기간
3. 운영 검문(input_gate)이 학습용 전처리와 같은 판정을 내리는지 확인
4. outputs/data/ 에 샷 단위 결과 저장 (외삽셋은 external_*), X 세팅·다른 기록 흐름은 outputs/data/set_aside/ 에 따로 보관 (P13)
"""
import numpy as np
import pandas as pd

from src.cleaning import (check_channels, check_rpm, load_external_rows, load_labeled_rows, load_unlabeled_rows,
                          to_shots)
from src.config import BACK_PRESSURE_NOTE, OUT_DIR
from src.gate import input_gate
from src.loading import verify_contest_mapping


def step_counts(lab: pd.DataFrame, ext: pd.DataFrame, unl: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, df in (("labeled", lab), ("external", ext), ("unlabeled", unl)):
        for p, g in df.groupby("product"):
            rows.append({"source": name, "product": p, "rows": len(g),
                         "P6_second_stream": int(g["second_stream"].sum()),
                         "P7_setting_mismatch": int((~g["setting_ok"] & ~g["second_stream"]).sum()),
                         "P8_invalid_cycle": int(g["invalid_cycle"].sum()),
                         "P9_dup_of_labeled": int(g["dup_of_labeled"].sum()) if "dup_of_labeled" in g else 0,
                         "usable": int(g["usable"].sum()) if "usable" in g else int(g["setting_ok"].sum())})
    return pd.DataFrame(rows)


def check_gate(*frames: pd.DataFrame) -> None:
    for df in frames:
        g = input_gate(df.assign(Average_Screw_RPM=df["rpm_raw"]))
        assert np.allclose(g["Average_Screw_RPM"], df["Average_Screw_RPM"]), "RPM 값 기준과 시점 기준이 다름"
        assert (g["gate"].eq("score") == (df["setting_ok"] & ~df["invalid_cycle"])).all(), "검문과 전처리 판정이 다름"


def _write(df: pd.DataFrame, path) -> None:
    """parquet(분석용)과 csv(공유용, 엑셀 한글 호환 utf-8-sig)를 같이 저장."""
    df.to_parquet(path.with_suffix(".parquet"), index=False)
    df.to_csv(path.with_suffix(".csv"), index=False, encoding="utf-8-sig")


def save(lab: pd.DataFrame, ext: pd.DataFrame, unl: pd.DataFrame) -> pd.DataFrame:
    out = OUT_DIR / "data"
    (out / "set_aside").mkdir(parents=True, exist_ok=True)
    _write(lab, out / "labeled_rows")
    _write(to_shots(lab), out / "labeled_shots")
    _write(ext, out / "external_rows")
    _write(to_shots(ext), out / "external_shots")
    _write(to_shots(unl[unl["usable"]]), out / "unlabeled_shots")
    both = pd.concat([lab.assign(source="labeled"), ext.assign(source="external"), unl.assign(source="unlabeled")],
                     ignore_index=True)
    _write(both[~both["setting_ok"] & ~both["second_stream"]], out / "set_aside" / "foreign_setting_rows")
    _write(both[both["second_stream"]], out / "set_aside" / "second_stream_rows")
    return pd.crosstab([both["source"], both["product"]], both["setting"])


def main() -> None:
    print("[1] 대회 파일 ↔ 원본 재표준화 검증 (P4)")
    print(verify_contest_mapping().to_string(index=False))

    lab = load_labeled_rows()
    ext = load_external_rows()
    unl = load_unlabeled_rows(lab)
    both = pd.concat([lab, ext, unl[~unl["second_stream"]]])
    check_rpm(both)
    check_channels(both)
    print("\n[2] 단계별 제외 행 수")
    print(step_counts(lab, ext, unl).to_string(index=False))

    check_gate(lab, ext, unl)
    print("\n[3] 운영 검문 판정 일치 확인: 통과")

    print(f"\n[4] 세팅별 행 수 → 저장: {OUT_DIR / 'data'}")
    print(save(lab, ext, unl).to_string())
    print("\n배압:", BACK_PRESSURE_NOTE)


if __name__ == "__main__":
    main()
