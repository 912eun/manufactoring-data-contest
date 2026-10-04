"""P1 로딩, P4 대회 파일 ↔ 원본 연결 검증."""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from .config import CONTEST_FILES, FEATS, STRING_COLUMNS, data_file


def read_raw(filename: str) -> pd.DataFrame:
    """P1: 식별자 앞자리 0, Reason의 문자열 'None'을 보존해서 읽고 완전 중복 행을 제거한다."""
    df = pd.read_csv(data_file(filename), low_memory=False,
                     dtype={c: "string" for c in STRING_COLUMNS},
                     keep_default_na=False, na_values=[""])
    return df.drop_duplicates()


def provided_label_ids() -> set:
    """대회 라벨 파일의 `Unnamed: 0`이 가리키는 원본 `_id`.

    moldset_labeled.csv에는 대회 파일에 없는 CN7 행이 더 들어 있으므로 파일 전체를 쓰면 안 된다.
    """
    keys = read_raw("moldset_labeled.csv")[["Unnamed: 0", "_id"]]
    used = pd.concat([read_raw(f)["Unnamed: 0"] for (_, s), f in CONTEST_FILES.items() if s == "labeled"])
    return set(keys.loc[keys["Unnamed: 0"].isin(used), "_id"])


def verify_contest_mapping() -> pd.DataFrame:
    """P4: 대회 파일이 가리키는 원본 24개 공정값을 파일별로 다시 표준화하면 제공 값과 같은지 확인.

    라벨 파일은 moldset_labeled.csv의 `_id`를 거쳐 labeled_data.csv와 연결한다.
    여기서 쓰는 스케일러는 재현 검증용이며 학습에 쓰지 않는다.
    """
    keys = read_raw("moldset_labeled.csv")[["Unnamed: 0", "_id"]]
    raw_lab = keys.merge(read_raw("labeled_data.csv"), on="_id", how="left", validate="1:1", indicator=True)
    assert raw_lab["_merge"].eq("both").all(), "라벨 원본에 없는 _id"
    raw = {"labeled": raw_lab.drop(columns="_merge"), "unlabeled": read_raw("unlabeled_data.csv")}
    rows = []
    for (product, status), fname in CONTEST_FILES.items():
        contest = read_raw(fname)
        src = raw[status]
        src = src[src["Unnamed: 0"].isin(contest["Unnamed: 0"])]
        j = contest.merge(src, on="Unnamed: 0", how="left", validate="1:1",
                          suffixes=("__provided", ""), indicator=True)
        assert j["_merge"].eq("both").all(), f"원본 미매칭: {fname}"
        prov = j[[c + "__provided" for c in FEATS]].to_numpy(float)
        recon = StandardScaler().fit_transform(j[FEATS].to_numpy(float))
        err = np.abs(recon - prov).max()
        assert err <= 1e-10, f"재표준화 불일치 {err}: {fname}"
        assert j["PART_NAME"].str.startswith(product).all(), f"품목 불일치: {fname}"
        if status == "labeled":
            assert (j["PassOrFail__provided"].astype(int).to_numpy()
                    == j["PassOrFail"].map({"Y": 0, "N": 1}).to_numpy()).all(), f"라벨 불일치: {fname}"
        rows.append({"file": fname, "rows": len(j), "max_abs_error": err})
    return pd.DataFrame(rows)
