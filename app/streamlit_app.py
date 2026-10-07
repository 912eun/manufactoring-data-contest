"""사출 공정 경보 운영 + 실험 환경(가상 사출기) 대시보드. streamlit run app/streamlit_app.py

운영(실측)    : 실제 CN7·RG3 공정 흐름을 재생하며 탐지 모델 경고, 운영 규칙에 따른 검사 대기열, 실제 라벨을 보여 준다.
실험 환경(twin): 데이터·배경지식 기반 가상 사출기(twin/sim.py + 제품 프로필)를 앱 안에서 돌려, 불량이 드물어 실측으로는
                못 하는 실험(모델·정책·조건·센서)을 한다. 근거: docs/10_simulator_pipeline.md
"""
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(__file__).parent / "data"
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MFG_DATA_DIR", str(DATA))

import altair as alt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from bench import detectors as det  # noqa: E402
from src.config import FEATS  # noqa: E402
from twin import sim as T  # noqa: E402
from twin.policy import run_day  # noqa: E402
from twin.profile import load as load_profile  # noqa: E402

st.set_page_config(page_title="사출 공정 경보·실험 환경", page_icon="🏭", layout="wide")

BLUE, ORANGE, AQUA, YELLOW, MAGENTA, VIOLET, RED, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#4a3aa7", "#e34948", "#8a8984"
INK2 = "#52514e"
MODEL_KO = {"final_deploy": "최종 AE (배포 설정)", "final_ae": "최종 AE (첫 라벨 전 학습, 실측 평가용)",
            "ae": "AE (이전 재구현)", "iforest": "Isolation Forest", "speed_rule": "사출속도 규칙"}
MODEL_COLOR = [VIOLET, BLUE, GRAY, ORANGE, AQUA]
PRECOMP = ("final_deploy", "final_ae")                        # torch가 필요한 최종 모델: app/export_data.py가 점수를 미리 계산
LIVE = ("ae", "iforest", "speed_rule")
PERIOD_KO = {"train": "모델 학습 30일", "unlabeled": "비라벨", "interp": "보간(제공 라벨)", "extrap": "외삽(10/27~)"}
TYPE_KO = {"gas": "가스", "short_vent": "벤트 미성형", "short_machine": "설비 급변 미성형", "startup": "초기(기동·교체)", "sporadic": "산발"}
TYPE_COLOR = {"가스": ORANGE, "벤트 미성형": MAGENTA, "설비 급변 미성형": RED, "초기(기동·교체)": YELLOW, "산발": GRAY}
ORDER_RATE, RH_RR, ORDER_STARTUP = 0.005, 1.30, 0.1          # bench/lab.py와 같은 값


# ---------------------------------------------------------------- 공통
@st.cache_data
def load_timeline():
    t = pd.read_csv(DATA / "timeline.csv.gz", parse_dates=["ts"])
    return {p: g.reset_index(drop=True) for p, g in t.groupby("product")}


@st.cache_resource
def load_detector(name, prod):
    return det.REGISTRY[name]().fit(pd.read_csv(DATA / f"train_{prod}.csv.gz", parse_dates=["ts"]))


@st.cache_data
def real_scores(name, prod):
    if name in PRECOMP:
        f = pd.read_csv(DATA / "final_scores.csv.gz")
        f = f[f["product"] == prod].reset_index(drop=True)
        return f[f"score_{name}"].to_numpy(), float(pd.read_csv(DATA / "final_thr.csv").set_index(["product", "model"]).loc[(prod, name), "thr"])
    g, d = load_timeline()[prod], load_detector(name, prod)
    s = np.concatenate([d.score(b[FEATS], np.zeros(len(b), int)) for _, b in g.groupby("session", sort=False)])
    return s, float(d.thr)


def after_order(g, n):
    new = g["lot"].ne(g["lot"].shift()) & g["lot"].shift().notna()
    f = np.zeros(len(g), bool)
    for i in np.where(new)[0]:
        f[i:i + n] = True
    return f


with st.sidebar:
    st.header("공통 설정")
    prod = st.selectbox("제품", ["CN7", "RG3"])
    model = st.selectbox("탐지 모델", list(MODEL_KO), format_func=lambda m: MODEL_KO.get(m, m))
    st.caption("최종 모델 = 팀 최종 AE(run_final.py 경보 모델: CN7 사이클 13변수·직전 30일, RG3 24변수·과거 전체, 같은 세션 기준 비율, "
               "holdout 99.5% 경보선). '배포 설정'은 제공 기간 끝까지 학습(라벨 기간 포함), '실측 평가용'은 첫 라벨 전까지만 학습.")

st.title("사출 공정 경보 운영 · 실험 환경")
tab_ops, tab_wm, tab_lab, tab_res, tab_about = st.tabs(["운영 (실측)", "실험 환경: 학습형 월드 모델", "실험 환경: 메커니즘 시뮬레이터", "검증·실험 결과", "파이프라인 · 모델 연결"])

# ---------------------------------------------------------------- 운영 (실측)
with tab_ops:
    st.caption("실제 공정 흐름을 재생합니다. 불량 표시는 **실제 라벨**이며 라벨이 있는 구간(보간·외삽)에만 있습니다.")
    g_all = load_timeline()[prod].copy()
    score, thr = real_scores(model, prod)
    g_all["score"], g_all["warn"] = score, np.nan_to_num(score) > thr
    c1, c2, c3 = st.columns(3)
    n_after = c1.slider("생산지시 교체 후 검사 샷 수", 0, 100, 50, 10, key="ops_n")
    rand_k = c2.slider("습도 가중 무작위 검사 %", 0.0, 10.0, 2.0, 0.5, key="ops_k") / 100
    seed = c3.number_input("무작위 시드", 0, 999, 0, key="ops_seed")
    rng = np.random.default_rng(int(seed))
    alarm = g_all["warn"].to_numpy().copy()
    for i in np.where(g_all["warn"])[0]:
        alarm[i:i + 3] = True
    g_all["after_order"] = after_order(g_all, n_after)
    g_all["random"] = rng.random(len(g_all)) < rand_k * RH_RR ** g_all["rh"].to_numpy()
    g_all["inspect"] = alarm | g_all["after_order"] | g_all["random"]
    g_all["reason_insp"] = np.select([alarm, g_all["after_order"], g_all["random"]], ["모델 경고", "생산지시 교체 후", "습도 가중 무작위"], "")

    rows = []
    for per, b in g_all.groupby("period"):
        good, bad = b["y"] == 0, b["y"] == 1
        rows.append({"구간": PERIOD_KO[per], "샷": len(b), "경고 %": 100 * b["warn"].mean(), "검사 %": 100 * b["inspect"].mean(),
                     "라벨 양품 오경보 %": 100 * b.loc[good, "warn"].mean() if good.any() else np.nan,
                     "불량(라벨)": int(bad.sum()), "검사로 잡힌 불량": int((bad & b["inspect"]).sum()) if bad.any() else np.nan})
    st.dataframe(pd.DataFrame(rows).round(2), hide_index=True, use_container_width=True)
    st.caption("'모델 학습 30일' 구간은 모델이 학습한 데이터라 경고율이 낙관적입니다.")

    sess = g_all.groupby("session").agg(start=("ts", "min"), shots=("ts", "size"), period=("period", lambda x: x.mode()[0]),
                                        defects=("y", lambda x: int((x == 1).sum())), warns=("warn", "sum")).reset_index()
    sess = sess[sess["shots"] >= 60]
    labels = {r.session: f"{r.start:%m-%d %H:%M} · {PERIOD_KO[r.period]} · {r.shots}샷 · 실제 불량 {r.defects} · 경고 {r.warns}" for r in sess.itertuples()}
    pick = st.selectbox("세션 (가동 구간)", list(labels), format_func=labels.get,
                        index=int(np.argmax(3 * sess["defects"].to_numpy() + sess["warns"].to_numpy())))
    g = g_all[g_all["session"] == pick].reset_index(drop=True)
    g["shot"] = np.arange(len(g))
    if len(g) > 600:
        ev = np.where((g["y"] == 1) | g["warn"])[0]
        a = st.slider("재생 구간 시작 샷 (600샷씩)", 0, len(g) - 600, int(np.clip((ev[0] if len(ev) else 0) - 100, 0, len(g) - 600)), 50)
        g = g.iloc[a:a + 600].reset_index(drop=True)
    cc1, cc2 = st.columns([1, 3])
    speed = cc1.select_slider("재생 속도 (샷/초)", [5, 10, 25, 50, 100], value=25)
    play = cc2.button("▶ 재생", type="primary")
    kpi, chart_box, queue_box = st.empty(), st.empty(), st.empty()

    def draw(n):
        h = g.iloc[:n]
        bad = (h["y"] == 1).to_numpy()
        k = kpi.columns(4)
        k[0].metric("진행", f"{n}/{len(g)}샷")
        k[1].metric("경고", int(h["warn"].sum()))
        k[2].metric("검사", f"{int(h['inspect'].sum())}샷 ({100 * h['inspect'].mean():.1f}%)")
        k[3].metric("실제 불량 검출", f"{int((bad & h['inspect'].to_numpy()).sum())}/{int(bad.sum())}")
        x = alt.X("shot:Q", title="샷 (세션 안 번호)", scale=alt.Scale(domain=[int(g["shot"].min()), int(g["shot"].max())]))
        base = alt.Chart(h).encode(x=x)
        y = alt.Y("score:Q", title="탐지 점수", scale=alt.Scale(type="symlog"))
        top = alt.layer(base.mark_line(color=BLUE, strokeWidth=2).encode(y=y, tooltip=["shot", "ts", alt.Tooltip("score", format=".2f")]),
                        alt.Chart(pd.DataFrame({"thr": [thr]})).mark_rule(color=GRAY, strokeDash=[4, 4]).encode(y="thr:Q"),
                        base.transform_filter("datum.warn").mark_point(color=ORANGE, size=80, filled=True, stroke="white", strokeWidth=2).encode(y=y)
                        ).properties(height=220)
        lanes = pd.concat([h[h["after_order"]].assign(lane="교체 후"), h[h["inspect"]].assign(lane="검사"),
                           h[h["y"] == 1].assign(lane="실제 불량")])
        lane = alt.Chart(lanes).mark_tick(thickness=2).encode(
            x=x, y=alt.Y("lane:N", title=None, sort=["교체 후", "검사", "실제 불량"]),
            color=alt.Color("lane:N", scale=alt.Scale(domain=["교체 후", "검사", "실제 불량"], range=[YELLOW, AQUA, RED]), legend=None),
            tooltip=["shot", "lane", "reason"]).properties(height=90)
        spd = base.mark_line(color=GRAY, strokeWidth=1.5).encode(y=alt.Y("Max_Injection_Speed:Q", title="최대 사출속도", scale=alt.Scale(zero=False))).properties(height=110)
        chart_box.altair_chart(alt.vconcat(top, lane, spd).resolve_scale(x="shared"), use_container_width=True)
        q = h[h["inspect"]].tail(8)
        if len(q):
            q = q.assign(결과=np.where(q["y"] == 1, q["reason"].fillna("불량"), np.where(q["y"] == 0, "양품", "라벨 없음")))
            queue_box.dataframe(q[["shot", "ts", "reason_insp", "결과"]].iloc[::-1].rename(columns={"shot": "샷", "ts": "시각", "reason_insp": "검사 사유"}),
                                hide_index=True, use_container_width=True)

    if play:
        step = max(1, speed // 10)
        for n in range(1, len(g) + 1, step):
            draw(n)
            time.sleep(step / speed)
    draw(len(g))
    st.caption("파란 선 = 탐지 점수, 점선 = 임계(학습 30일 안에서만 결정), 주황 점 = 경고. 검사 = 경고 샷과 다음 2샷 + 교체 후 N샷 + 습도 가중 무작위.")

# ---------------------------------------------------------------- 실험 환경: 학습형 월드 모델
with tab_wm:
    st.caption("정상 공정 흐름은 **같은 공장 다른 사출기 데이터로 학습한 월드 모델(v10)**이 생성하고, 불량은 history matching으로 보정한 메커니즘과 "
               "데이터 기반 신호(10/16 설비 급변, 재료·수분형 계량 시간 변화)로 얹습니다. 우리 두 제품 데이터는 세션 시작 문맥(32샷)으로만 씁니다.")
    st.markdown("**월드 모델 현실성 판정** (생성/실측 비율 0.5~2, 구분 점수 < 0.2이면 통과)")
    st.dataframe(pd.read_csv(DATA / "wm_gate_summary.csv").round(2), hide_index=True, use_container_width=True)
    st.caption("같은 공장의 처음 보는 설비에서 정상 공정 흐름(흔들림·순변화·구분 점수)은 통과, 급변 건수는 고정 판정 표본에서 1.0~1.8배(90% 구간이 1 포함, CN7·RG3 대회 기간은 5.9배 과다 → 설비 급변은 메커니즘으로 따로 넣음). "
               "다른 회사 설비(scatimdata, KAMP #56)에서는 미통과 → 적용 범위 = 같은 공장 설비.")
    wd = pd.read_csv(DATA / "wm_days.csv.gz")
    wd = wd[wd["product"] == prod]
    day = st.selectbox("가상 하루", sorted(wd["day"].unique()), format_func=lambda k: f"{k + 1}일차")
    g = wd[wd["day"] == day]
    thr_m = float(g[f"thr_{model}"].iloc[0])
    x = alt.X("shot:Q", title="샷")
    b = alt.Chart(g).encode(x=x)
    sc = alt.layer(b.mark_line(color=BLUE, strokeWidth=1.5).encode(y=alt.Y(f"score_{model}:Q", title=f"탐지 점수 ({MODEL_KO.get(model, model)})", scale=alt.Scale(type="symlog"))),
                   alt.Chart(pd.DataFrame({"thr": [thr_m]})).mark_rule(color=GRAY, strokeDash=[4, 4]).encode(y="thr:Q")).properties(height=150)
    pt = b.mark_line(color=GRAY, strokeWidth=1.2).encode(y=alt.Y("Plasticizing_Time:Q", title="계량 시간", scale=alt.Scale(zero=False))).properties(height=100)
    ev = pd.concat([g[g["defect"].fillna("") != ""].assign(lane="불량", kind=lambda d: d["defect"]),
                    g[g["moist"]].assign(lane="수분 이상", kind="수분 이상"), g[g["order"]].assign(lane="생산지시 교체", kind="생산지시 교체"),
                    g[g[f"score_{model}"] > thr_m].assign(lane="모델 경고", kind="경고")])
    lanes = alt.Chart(ev).mark_tick(thickness=2).encode(
        x=x, y=alt.Y("lane:N", title=None, sort=["불량", "모델 경고", "수분 이상", "생산지시 교체"]),
        color=alt.Color("kind:N", scale=alt.Scale(domain=list(TYPE_COLOR) + ["수분 이상", "생산지시 교체", "경고"],
                                                 range=list(TYPE_COLOR.values()) + [BLUE, YELLOW, ORANGE]), title="표시"),
        tooltip=["shot", "kind"]).properties(height=120)
    st.altair_chart(alt.vconcat(sc, pt, lanes).resolve_scale(x="shared"), use_container_width=True)
    st.markdown("**월드 모델 시험장 결과 — 최종 구성 (월드 모델 v10 + 벤트 v2 + history matching v5, 제품당 가상 150일)**")
    c1, c2 = st.columns(2)
    c1.dataframe(pd.read_csv(DATA / "wm_v5_models.csv").round(2), hide_index=True, use_container_width=True)
    c2.dataframe(pd.read_csv(DATA / "wm_v5_gain.csv").round(2), hide_index=True, use_container_width=True)
    st.dataframe(pd.read_csv(DATA / "wm_v5_arl.csv").round(1), hide_index=True, use_container_width=True)
    st.markdown("**ABC 가중 앙상블(습도 효과를 실측 쪽으로)로 다시 돌린 정책 결과**")
    st.dataframe(pd.read_csv(DATA / "wm_abc_gain.csv").round(2), hide_index=True, use_container_width=True)
    st.markdown("**벤트 v2(며칠 누적 + 정비 초기화)로 다시 돌린 정책 결과** — 센서 정책(P4) 이득이 +40%p에서 +5~10%p로 감소, 운영 규칙(P3)은 유지")
    st.dataframe(pd.read_csv(DATA / "wm_v2_gain.csv").round(2), hide_index=True, use_container_width=True)
    st.markdown("**예측 검증: 실제 운영 기록 → 메커니즘 위험 → 실제 라벨 불량** (사후 수정 후, 독립 아님)")
    st.dataframe(pd.read_csv(DATA / "trace_validation_v2.csv").round(3), hide_index=True, use_container_width=True)
    st.markdown("**추가 센서 가치의 실측 확인** (scatimdata dataset2: 캐비티 압력 추가 시 품질 예측 R² 변화)")
    st.dataframe(pd.read_csv(DATA / "sensor_value.csv").round(3), hide_index=True, use_container_width=True)
    st.markdown("**전역 민감도 (Morris μ*): 어떤 메커니즘 파라미터가 결과를 좌우하나**")
    mo = pd.read_csv(DATA / "morris.csv")
    st.dataframe(mo.pivot_table(index="param", columns="output", values="mu_star").round(2), use_container_width=True)
    st.markdown("**외부 데이터: 재료 변화가 공정값에 드러나는 정도** (Zenodo 17240390, West & Klute 2025; 기준 구간 SD 단위)")
    ze = pd.read_csv(DATA / "zenodo_effects.csv")
    st.dataframe(ze.groupby("fam").median(numeric_only=True).round(1), use_container_width=True)

# ---------------------------------------------------------------- 실험 환경 (twin)
POLICIES = {
    "P0 무작위(P3와 같은 검사량)": None,
    "P1 경고+앞뒤10": dict(retro_n=10),
    "P2 P1+교체·기동후30": dict(retro_n=10, startup_n=30),
    "P3 P2+습도가중 무작위1%": dict(retro_n=10, startup_n=30, r_rand=0.01, rand_rh=RH_RR),
    "P4 P3+추가 센서": dict(retro_n=10, startup_n=30, r_rand=0.01, rand_rh=RH_RR, sensor_insp=(1.1, -0.5)),
}
POL_COLORS = [GRAY, BLUE, ORANGE, AQUA, VIOLET]


@st.cache_data
def load_ensemble():
    from twin.priors import PRIORS
    return pd.read_csv(DATA / "hm_accepted.csv")[list(PRIORS)].to_dict("records")


@st.cache_data(show_spinner="가상 사출기 실행 중…")
def run_twin(prod, model, n_days, seed, rh_z, order_x, vent_x, speed_off, temp_off, a_x, use_ens):
    pr = load_profile(DATA / f"profile_{prod}.npz")
    base = T.Params()
    ens = load_ensemble() if use_ens else None
    d_ = load_detector(model if model in LIVE else "ae", prod)
    rng = np.random.default_rng(seed)
    rows, first = [], None
    for k in range(n_days):
        th = ens[rng.integers(len(ens))] if use_ens else {"vent_rate": base.vent_rate, "a_rate": base.a_rate, "rh_rr": RH_RR, "order_startup": ORDER_STARTUP}
        th = {**th, "vent_rate": th["vent_rate"] * vent_x, "a_rate": th["a_rate"] * a_x}
        p = replace(base, profile=pr, order_rate=ORDER_RATE * order_x, rh_z=rh_z, speed_offset=speed_off, temp_offset=temp_off, **th)
        d = T.generate_day(rng, p)
        X = pd.DataFrame(d.X, columns=T.FEATS)
        sc = np.nan_to_num(d_.score(X, d.session), nan=0.0)
        truth = run_day(d, {})["_defect"]
        d.score = sc
        res = {}
        for name, pol in POLICIES.items():
            if pol is not None:
                res[name] = run_day(d, {"thr": d_.thr, **pol}, np.random.default_rng(k))
        vol = res["P3 P2+습도가중 무작위1%"]["inspected"] / len(X)
        d.score = np.zeros(len(X))
        res["P0 무작위(P3와 같은 검사량)"] = run_day(d, {"r_rand": vol}, np.random.default_rng(k))
        for name, o in res.items():
            rows.append({"day": k, "policy": name, "shots": o["shots"], "inspected": o["inspected"], "defects": o["defects"],
                         **{f"n_{t}": o[f"n_{t}"] for t in T.DEFECT_TYPES}, **{f"found_{t}": o[f"found_{t}"] for t in T.DEFECT_TYPES}})
        if k == 0:
            typ = np.array([""] * len(X), dtype=object)
            for j, t in enumerate(T.DEFECT_TYPES):
                typ[truth[:, j] & (typ == "")] = TYPE_KO[t]
            first = pd.DataFrame({"shot": np.arange(len(X)), "score": sc, "vent": d.v0 + p.vent_rate * np.arange(len(X)),
                                  "moist": d.moist, "order": d.order, "defect": typ,
                                  "inspect_P3": res["P3 P2+습도가중 무작위1%"]["_inspected"], "inspect_P4": res["P4 P3+추가 센서"]["_inspected"]})
    return pd.DataFrame(rows), first, float(d_.thr)


with tab_lab:
    st.caption("데이터로 보정하고(세션 구조·실측 잔차·해상도) 문헌 메커니즘(벤트 막힘 → 가스 에피소드 → 벤트 미성형, 수분, 설비 급변, "
               "냉간 기동·생산지시 교체)을 넣은 **가상 사출기**입니다. 숨은 상태와 불량의 참값을 알 수 있어서, 실측으로는 못 하는 비교를 합니다. "
               "불량 크기는 가정이므로 **방향과 상대 비교**로 읽으세요.")
    c = st.columns(4)
    rh_z = c[0].slider("그날 습도 (z)", -2.0, 2.0, 0.0, 0.5)
    order_x = c[1].slider("생산지시 교체 빈도 ×", 0.0, 3.0, 1.0, 0.5)
    vent_x = c[2].slider("벤트 막힘 속도 ×", 0.5, 3.0, 1.0, 0.25)
    a_x = c[3].slider("설비 급변 빈도 ×", 0.0, 5.0, 1.0, 0.5)
    c = st.columns(4)
    speed_off = c[0].slider("사출속도 설정 이동 (SD)", -1.0, 1.0, 0.0, 0.5)
    temp_off = c[1].slider("용융온도 설정 이동 (SD)", -1.0, 1.0, 0.0, 0.5)
    n_days = c[2].slider("가상 일수 (하루 1,300샷)", 3, 30, 10)
    tseed = c[3].number_input("시드", 0, 999, 0, key="twin_seed")
    use_ens = st.toggle("history matching 앙상블 사용 (하루마다 실측과 맞는 파라미터 세트 중 하나를 뽑음)", True,
                        help="문헌 기반 사전 범위 400세트 중 실측 요약통계(로트 불량률·가스 비중·초기 불량 비중·가스-미성형 동반·교체 후 집중·습도 RR)와 "
                             "맞는 세트만 사용. 슬라이더 배율은 그 세트 값에 곱해집니다. 끄면 기준 파라미터 하나로 실행")
    if model not in LIVE:
        st.info("최종 AE는 torch가 필요해 이 탭(즉석 실행)에서는 AE 재구현으로 대신합니다. 최종 AE 결과는 '학습형 월드 모델' 탭의 시험장 결과를 보세요.")
    df, first, tthr = run_twin(prod, model, n_days, int(tseed), rh_z, order_x, vent_x, speed_off, temp_off, a_x, use_ens)

    g = df.groupby("policy", sort=False).sum(numeric_only=True)
    t = pd.DataFrame({"검사량 %": 100 * g["inspected"] / g["shots"],
                      "검출 %": 100 * g[[f"found_{x}" for x in T.DEFECT_TYPES]].sum(1) / g["defects"].replace(0, np.nan)})
    for x in T.DEFECT_TYPES:
        t[TYPE_KO[x]] = 100 * g[f"found_{x}"] / g[f"n_{x}"].replace(0, np.nan)
    t = t.reindex(list(POLICIES))
    t.index.name = "정책"
    t = t.reset_index()
    tot = g.iloc[0]
    nd = max(tot["defects"], 1)
    m = st.columns(4)
    m[0].metric("불량률", f"{1000 * tot['defects'] / tot['shots']:.1f} / 1000샷")
    m[1].metric("가스·벤트 미성형 (안 보임)", f"{(tot['n_gas'] + tot['n_short_vent']) / nd:.0%}")
    m[2].metric("설비 급변 미성형 (보임)", f"{tot['n_short_machine'] / nd:.0%}")
    m[3].metric("초기(기동·교체)", f"{tot['n_startup'] / nd:.0%}")

    cd = pd.DataFrame({"policy": t["정책"], "catch": t["검출 %"], "insp": t["검사량 %"]})
    cd["label"] = [f"{c_:.1f}% (검사 {i:.1f}%)" for c_, i in zip(cd["catch"], cd["insp"])]
    ysc = alt.Y("policy:N", sort=list(POLICIES), title=None, axis=alt.Axis(labelLimit=260))
    bars = alt.Chart(cd).mark_bar(cornerRadiusEnd=4).encode(
        y=ysc, x=alt.X("catch:Q", title="불량 검출 %", scale=alt.Scale(domain=[0, 100])),
        color=alt.Color("policy:N", scale=alt.Scale(domain=list(POLICIES), range=POL_COLORS), legend=None),
        tooltip=[alt.Tooltip("policy:N", title="정책"), alt.Tooltip("insp:Q", title="검사량 %", format=".1f"), alt.Tooltip("catch:Q", title="검출 %", format=".1f")])
    lab = alt.Chart(cd).mark_text(align="left", dx=6, color=INK2).encode(y=ysc, x="catch:Q", text="label:N")
    st.altair_chart((bars + lab).properties(height=210), use_container_width=True)
    st.dataframe(t.round(1), hide_index=True, use_container_width=True)

    st.subheader("가상 하루 들여다보기 (1일차)")
    x = alt.X("shot:Q", title="샷")
    b = alt.Chart(first).encode(x=x)
    vent = b.mark_line(color=VIOLET, strokeWidth=2).encode(y=alt.Y("vent:Q", title="벤트 막힘 (숨은 상태)")).properties(height=110)
    scr = alt.layer(b.mark_line(color=BLUE, strokeWidth=1.5).encode(y=alt.Y("score:Q", title="탐지 점수", scale=alt.Scale(type="symlog"))),
                    alt.Chart(pd.DataFrame({"thr": [tthr]})).mark_rule(color=GRAY, strokeDash=[4, 4]).encode(y="thr:Q")).properties(height=140)
    ev = pd.concat([first[first["defect"] != ""].assign(lane="불량", kind=lambda d: d["defect"]),
                    first[first["moist"]].assign(lane="수분 이상", kind="수분 이상"),
                    first[first["order"]].assign(lane="생산지시 교체", kind="생산지시 교체"),
                    first[first["inspect_P3"]].assign(lane="검사 P3", kind="검사"),
                    first[first["inspect_P4"]].assign(lane="검사 P4(센서)", kind="검사")])
    dom = list(TYPE_COLOR) + ["수분 이상", "생산지시 교체", "검사"]
    rngc = list(TYPE_COLOR.values()) + [BLUE, YELLOW, AQUA]
    lanes = alt.Chart(ev).mark_tick(thickness=2).encode(
        x=x, y=alt.Y("lane:N", title=None, sort=["불량", "수분 이상", "생산지시 교체", "검사 P3", "검사 P4(센서)"]),
        color=alt.Color("kind:N", scale=alt.Scale(domain=dom, range=rngc), title="표시"), tooltip=["shot", "kind"]).properties(height=150)
    st.altair_chart(alt.vconcat(vent, scr, lanes).resolve_scale(x="shared"), use_container_width=True)
    st.caption("벤트 막힘은 청소 없이 하루 동안 쌓입니다. 막힘이 높아지면 가스 에피소드가 잦아지고 끝무렵 벤트 미성형이 납니다. "
               "공정값 탐지 점수에는 나타나지 않고, 추가 센서(벤트 가스 압력·캐비티 압력) 정책 P4에서 잡힙니다.")

# ---------------------------------------------------------------- 검증·실험 결과
with tab_res:
    st.subheader("1. 시뮬레이터 현실성 기준 (생성/실측 비율, 0.5~2배면 통과)")
    st.markdown("**학습형 월드 모델 (GRU)**: 되돌림·해상도 반올림 후에도 급변·경고 패턴 미재현 → 실험 환경으로 쓰지 않음")
    sg = pd.read_csv(DATA / "sim_gate.csv")
    st.dataframe(sg[["product", "sim", "G1_spread_ratio", "G3_jump_ratio", "G2_ae_ratio", "G2_iforest_ratio", "G2_speed_rule_ratio", "pass"]].round(2),
                 hide_index=True, use_container_width=True)
    st.markdown("**데이터·배경지식 기반 가상 사출기 (twin)**: 첫 라벨 이후 실측 대비. 흔들림·급변은 맞고, 경고율 차이는 "
                "잔차를 가져온 기간과 확인 기간 사이의 공정 변화가 큼 (잔차 기간 실측 대비로는 0.4~0.6배)")
    tg = pd.read_csv(DATA / "twin_gate.csv")
    st.dataframe(tg[["product", "sim", "G1_spread", "G3_jump", "G2_ae", "G2_iforest", "G2_speed_rule", "pass"]].round(2), hide_index=True, use_container_width=True)
    st.subheader("2. 실측: 양품 오경보율과 불량 유형별 경고")
    e1 = pd.read_csv(DATA / "e1_falsealarm.csv").rename(columns={
        "product": "제품", "period": "구간", "model": "모델", "good_shots": "양품 샷", "undecided_%": "판정불가 %",
        "false_alarm_%": "오경보 %", "defects": "불량 샷", "defects_warned": "경고된 불량"}).replace({"interp": "보간", "extrap": "외삽"})
    st.dataframe(e1.round(2), hide_index=True, use_container_width=True)
    st.dataframe(pd.read_csv(DATA / "e1_by_reason.csv").pivot_table(index=["product", "period", "reason"], columns="model", values="warned", aggfunc="first"),
                 use_container_width=True)
    st.subheader("3. 실측 정상 세션 고장 주입 감도 (×1 = 10/16 실제 급변 크기)")
    e2 = pd.read_csv(DATA / "e2_inject.csv")
    st.altair_chart(alt.Chart(e2).mark_line(point=alt.OverlayMarkDef(size=60, filled=True), strokeWidth=2).encode(
        x=alt.X("scale:O", title="주입 크기"), y=alt.Y("within2:Q", title="2샷 안 검출", axis=alt.Axis(format="%")),
        color=alt.Color("model:N", scale=alt.Scale(domain=list(MODEL_KO), range=MODEL_COLOR), title="모델"),
        column=alt.Column("product:N", title=None)).properties(width=300, height=200))
    st.caption("모든 모델의 학습 구간 밖 세션만 사용(RG3는 3세션). 주입 패턴이 사출속도 위주라 사출속도 규칙에 유리한 시험입니다. 감도는 실제 Recall이 아닙니다. "
               "최종 AE RG3는 첫 라벨 전 학습 버전이라 10월 공정이 학습 분포 밖(재구성 오차 ~80배)이어서 주입이 비율에 드러나지 않습니다.")
    st.subheader("4. 실험 환경 파라미터 보정 (history matching)")
    st.caption("문헌 기반 사전 범위에서 400세트 → 실측 요약통계 6개와 비타당도 < 3인 세트만 남김 (Vernon et al. 2010, Kennedy & O'Hagan 2001). "
               "개별 파라미터는 거의 좁혀지지 않고(사전 범위의 80~92%) 조합이 제약됨 → 결론은 앙상블 전체로 냄")
    st.dataframe(pd.read_csv(DATA / "hm_summary.csv"), hide_index=True, use_container_width=True)
    st.subheader("5. 앙상블 실험 결과 (제품당 가상 150일, 고장 강도 4단계 × 60일)")
    st.markdown("**모델 적용: 유형별 '그 샷~다음 2샷 안 경고' 비율**")
    st.dataframe(pd.read_csv(DATA / "ens_models.csv").round(2), hide_index=True, use_container_width=True)
    st.markdown("**정책: 같은 검사량 무작위 대비 (하루 부트스트랩, 세트별 이득이 양수인 비율)**")
    st.dataframe(pd.read_csv(DATA / "ens_gain.csv").round(2), hide_index=True, use_container_width=True)
    st.markdown("**고장 강도 (Tennessee Eastman식) · 평균 런 길이 (SPC)**")
    c1, c2 = st.columns(2)
    c1.dataframe(pd.read_csv(DATA / "ens_intensity.csv").round(3), hide_index=True, use_container_width=True)
    c2.dataframe(pd.read_csv(DATA / "ens_arl.csv").round(1), hide_index=True, use_container_width=True)
    st.subheader("6. 기준 파라미터 실험 · 가정 민감도 (제품당 가상 150일, 조건 실험 100일)")
    st.markdown("**모델 적용: 불량 유형별 '그 샷~다음 2샷 안 경고' 비율**")
    st.dataframe(pd.read_csv(DATA / "lab_models.csv").round(2), hide_index=True, use_container_width=True)
    st.markdown("**정책: 같은 검사량 무작위 대비 검출 차이 (%p, 하루 부트스트랩 5~95%)**")
    st.dataframe(pd.read_csv(DATA / "lab_policy_gain.csv").round(1), hide_index=True, use_container_width=True)
    st.markdown("**조건 실험: 하나씩 바꿨을 때 불량률(1,000샷당)과 P2 정책 검출 (선택한 모델)**")
    lc = pd.read_csv(DATA / "lab_conditions.csv")
    st.dataframe(lc[lc["model"] == (model if model in LIVE else "ae")].drop(columns="model").round(2), hide_index=True, use_container_width=True)
    st.markdown("**가정 민감도: 근거가 약한 가정을 문헌 범위로 바꿔도 결론(C1 숨은 불량 미검출, C2 운영 규칙 > 무작위, C3 센서 > 무작위)이 유지되나**")
    st.dataframe(pd.read_csv(DATA / "lab_robust.csv").round(1), hide_index=True, use_container_width=True)

# ---------------------------------------------------------------- 파이프라인
with tab_about:
    st.markdown("""
### 두 축
| | 운영 (실측) | 실험 환경 (가상 사출기) |
|---|---|---|
| 목적 | 실제 경보·검사 운영, 실제 오경보 측정 | 불량이 드물어 실측으로 못 하는 실험: 모델 비교, 새 정책, 불량에 영향을 주는 조건, 추가 센서 효과 |
| 데이터 | CN7·RG3 실측 흐름과 실제 라벨 | 실측 보정(세션 구조·잔차·해상도) + 문헌 메커니즘 + 데이터에서 확인된 외부 요인(습도·생산지시 교체) |
| 결과의 성격 | 실제 성능 (사건 수가 적음) | 가정의 결과 (방향·상대 비교) |

### 현장 파이프라인
| 단계 | 입력 | 처리 | 출력 → 현장 조치 |
|---|---|---|---|
| ① 수집·검문 | 사출기 24개 공정값, 생산지시, 외기 습도 | 단위·해상도·다른 기록 흐름 검문 | 정제 샷 흐름 |
| ② 샷 경고 | 정제 샷 | 탐지 모델 점수 > 임계 | 그 샷과 다음 2샷 검사 |
| ③ 운영 규칙 | 생산지시 교체·재가동 | 교체 후 N샷 표시 | 교체 직후 강화 검사 |
| ④ 위험 가중 | 습도 | 무작위 검사 비율 × 1.30^습도z | 습한 날 표본 검사 확대 |
| ⑤ 검사 대기열 | ②~④ | 사유별 우선순위 | 검사자 화면 |
| ⑥ 피드백 | 검사 결과·불량 유형 | 실험 환경 가정 갱신, 모델 재학습 | 규칙·모델 갱신 |
| ⑦ 추가 센서 | 캐비티 압력, 벤트 가스, 건조기 이슬점 | 숨은 불량(가스·벤트 미성형) 관측 | 실험 환경에서 효과를 먼저 확인 |

### 최종 모델 연결
팀 최종 모델(`run_final.py`의 경보 모델, `src/autoencoder.ShotAE`)을 `bench/detectors.py`의 `FinalAE`(첫 라벨 전 학습, 실측 평가용)와
`FinalAEDeploy`(배포 설정)로 감쌌습니다. 전체 재현: `bash run_simulator_final.sh`
""")
