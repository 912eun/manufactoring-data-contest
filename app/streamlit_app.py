"""사출 공정 디지털 트윈 대시보드. streamlit run app/streamlit_app.py

실측 생산 흐름(CN7·RG3 사출기 공정값·생산지시·습도)을 재생하고, 관측할 수 없는 불량 발생은 시나리오로 얹어
탐지 모델 경고 → 검사 대상 선정까지의 현장 파이프라인을 보여 준다. 근거와 설정: bench/twin.py, docs/10_simulator_pipeline.md
"""
import os
import sys
import time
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
from bench.scenario import MIX, after_order_mask, policies, score_with_injections, simulate_defects  # noqa: E402
from src.config import FEATS  # noqa: E402

st.set_page_config(page_title="사출 공정 디지털 트윈", page_icon="🏭", layout="wide")

BLUE, ORANGE, AQUA, YELLOW, RED = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e34948"
GRAY = "#8a8984"
POLICY_COLORS = {"P0 무작위(같은 검사량)": GRAY, "P1 경고": BLUE, "P2 경고+교체후50": ORANGE, "P3 P2+습도가중 무작위": AQUA}
TYPE_KO = {"A": "A형 설비 급변(보임)", "startup": "초기형(교체 직후)", "hidden": "숨은형(가스 등, 안 보임)"}
MODEL_KO = {"ae": "AE (팀원 모델 재구현, 임시)", "iforest": "Isolation Forest", "speed_rule": "사출속도 규칙"}


# ---------------------------------------------------------------- 데이터·모델
@st.cache_data
def load_timeline():
    t = pd.read_csv(DATA / "timeline.csv.gz", parse_dates=["ts"])
    return {p: g.reset_index(drop=True) for p, g in t.groupby("product")}


@st.cache_resource
def load_detector(name, prod):
    train = pd.read_csv(DATA / f"train_{prod}.csv.gz", parse_dates=["ts"])
    d = det.REGISTRY[name]().fit(train)
    g = load_timeline()[prod]
    d.base = np.concatenate([d.score(b[FEATS], np.zeros(len(b), int)) for _, b in g.groupby("session", sort=False)])
    return d


@st.cache_data
def simulate(prod, model, rate, rr_h, rr_o, startup, n_after, rand_k, seed):
    g = load_timeline()[prod].copy()
    g["after_order"] = after_order_mask(g, 50)                     # 시나리오(참값)의 교체 후 구간은 50샷 고정
    rng = np.random.default_rng(seed)
    typ, inj = simulate_defects(g, rate, rng, rr_h, rr_o, startup)
    d = load_detector(model, prod)
    score = score_with_injections(g, d, inj) if inj else d.base
    warn = np.nan_to_num(score) > d.thr
    gp = g.assign(after_order=after_order_mask(g, n_after))         # 정책의 교체 후 검사 구간 (조정 가능)
    sel = policies(gp, warn, rng, rand_k, rr_h)
    out = g[["ts", "session", "lot", "rh", "Max_Injection_Speed"]].assign(
        score=score, warn=warn, defect=typ, after_order=gp["after_order"].to_numpy(), **{k: v for k, v in sel.items()})
    return out, float(d.thr), [(i, L, s) for i, L, s in inj]


def policy_table(df):
    rows = []
    for pol in POLICY_COLORS:
        sel = df[pol].to_numpy()
        bad = df["defect"].to_numpy() != ""
        r = {"정책": pol, "검사량 %": 100 * sel.mean(), "검출 %": 100 * sel[bad].mean() if bad.any() else np.nan}
        for t, ko in TYPE_KO.items():
            k = df["defect"].to_numpy() == t
            r[ko] = 100 * sel[k].mean() if k.any() else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 사이드바
with st.sidebar:
    st.header("설정")
    prod = st.selectbox("제품", ["CN7", "RG3"])
    model = st.selectbox("탐지 모델", list(det.REGISTRY), format_func=lambda m: MODEL_KO.get(m, m))
    st.caption("최종 모델이 정해지면 bench/detectors.py의 REGISTRY에 추가하면 여기에 나타납니다.")
    st.subheader("불량 시나리오 (가정)")
    rate = st.select_slider("전체 불량률", [0.005, 0.01, 0.02, 0.05], value=0.01, format_func=lambda v: f"{v:.1%}")
    rr_h = st.slider("습도 1SD당 상대위험", 1.0, 2.0, 1.30, 0.05, help="데이터: 다른 제품 694로트에서 1.30 (구간 1.06~1.63)")
    rr_o = st.slider("생산지시 교체 후 50샷 상대위험", 1.0, 5.0, 3.0, 0.5, help="데이터: 우리 불량 오즈비 3.0~3.7 (사건 적음, 기술 통계)")
    startup = st.checkbox("초기형 불량 있음 (교체 직후)", True)
    st.subheader("검사 정책")
    n_after = st.slider("교체 후 검사 샷 수", 0, 100, 50, 10)
    rand_k = st.slider("습도 가중 무작위 검사 %", 0.0, 10.0, 2.0, 0.5) / 100
    seed = st.number_input("시드", 0, 999, 0)

df, thr, inj = simulate(prod, model, rate, rr_h, rr_o, startup, n_after, rand_k, int(seed))

st.title("사출 공정 디지털 트윈")
st.caption("실측 공정 흐름 재생 + 불량 시나리오 → 탐지 모델 경고 → 검사 대상 선정. 불량 발생 규칙은 데이터에서 온 방향·크기를 쓴 **가정**입니다.")
tab_live, tab_policy, tab_bench, tab_about = st.tabs(["라이브 재생", "정책 비교", "검증 결과", "파이프라인 · 모델 연결"])

# ---------------------------------------------------------------- 라이브 재생
with tab_live:
    sess = df.groupby("session").agg(start=("ts", "min"), shots=("ts", "size"), defects=("defect", lambda x: (x != "").sum()),
                                     warns=("warn", "sum")).reset_index()
    sess = sess[sess["shots"] >= 60]
    labels = {r.session: f"{r.start:%m-%d %H:%M} · {r.shots}샷 · 불량 {r.defects} · 경고 {r.warns}" for r in sess.itertuples()}
    pick = st.selectbox("세션 (가동 구간)", list(labels), format_func=labels.get,
                        index=int(np.argmax(sess["defects"].to_numpy() + 3 * sess["warns"].to_numpy())))
    g = df[df["session"] == pick].reset_index(drop=True)
    g["shot"] = np.arange(len(g))
    WMAX = 600
    if len(g) > WMAX:
        ev = np.where((g["defect"] != "") | g["warn"])[0]
        c0 = int(np.clip((ev[0] if len(ev) else 0) - 100, 0, len(g) - WMAX))
        a = st.slider("재생 구간 시작 샷 (세션이 길어 600샷씩 재생)", 0, len(g) - WMAX, c0, 50)
        g = g.iloc[a:a + WMAX].reset_index(drop=True)
    pol = st.radio("검사 정책", list(POLICY_COLORS), index=3, horizontal=True)
    c1, c2, c3 = st.columns([1, 1, 2])
    speed = c1.select_slider("재생 속도 (샷/초)", [5, 10, 25, 50, 100], value=25)
    reveal = c2.toggle("불량 정답 표시", True)
    play = c3.button("▶ 재생", type="primary")

    kpi = st.empty()
    chart_box = st.empty()
    queue_box = st.empty()

    def draw(n):
        h = g.iloc[:n]
        sel = h[pol].to_numpy()
        bad = h["defect"].to_numpy() != ""
        k = kpi.columns(4)
        k[0].metric("진행", f"{n}/{len(g)}샷")
        k[1].metric("경고", int(h["warn"].sum()))
        k[2].metric("검사", f"{int(sel.sum())}샷 ({100 * sel.mean():.1f}%)" if n else "0")
        k[3].metric("불량 검출", f"{int((sel & bad).sum())}/{int(bad.sum())}" if reveal else "숨김")
        base = alt.Chart(h).encode(x=alt.X("shot:Q", title="샷 (세션 안 번호)", scale=alt.Scale(domain=[int(g["shot"].min()), int(g["shot"].max())])))
        y = alt.Y("score:Q", title="탐지 점수", scale=alt.Scale(type="symlog"))
        line = base.mark_line(color=BLUE, strokeWidth=2).encode(y=y, tooltip=["shot", "ts", alt.Tooltip("score", format=".2f")])
        rule = alt.Chart(pd.DataFrame({"thr": [thr]})).mark_rule(color=GRAY, strokeDash=[4, 4]).encode(y="thr:Q")
        warn_pts = base.transform_filter("datum.warn").mark_point(color=ORANGE, size=80, filled=True, stroke="white", strokeWidth=2).encode(y=y)
        layers = [line, rule, warn_pts]
        insp = h[h[pol]].assign(lane="검사")
        layers_b = [alt.Chart(insp).mark_tick(color=AQUA, thickness=2).encode(x="shot:Q", y=alt.Y("lane:N", title=None))]
        if reveal:
            dd = h[h["defect"] != ""].assign(lane="불량", 유형=lambda x: x["defect"].map(TYPE_KO))
            layers_b.append(alt.Chart(dd).mark_tick(color=RED, thickness=2).encode(x="shot:Q", y="lane:N", tooltip=["shot", "유형"]))
        oo = h[h["after_order"]].assign(lane="교체 후")
        layers_b.append(alt.Chart(oo).mark_tick(color=YELLOW, thickness=2).encode(x="shot:Q", y="lane:N"))
        lanes = alt.layer(*layers_b).properties(height=90)
        spd = base.mark_line(color=GRAY, strokeWidth=1.5).encode(y=alt.Y("Max_Injection_Speed:Q", title="최대 사출속도", scale=alt.Scale(zero=False))).properties(height=110)
        chart_box.altair_chart(alt.vconcat(alt.layer(*layers).properties(height=230), lanes, spd).resolve_scale(x="shared"), use_container_width=True)
        q = h[h[pol]].tail(8).copy()
        if len(q):
            q["사유"] = np.where(q["warn"], "모델 경고", np.where(q["after_order"], "생산지시 교체 후", "습도 가중 무작위/경고 직후"))
            q["결과"] = np.where(q["defect"] != "", q["defect"].map(TYPE_KO), "양품") if reveal else "?"
            queue_box.dataframe(q[["shot", "ts", "사유", "결과"]].iloc[::-1].rename(columns={"shot": "샷", "ts": "시각"}),
                                hide_index=True, use_container_width=True)

    if play:
        step = max(1, speed // 10)
        for n in range(1, len(g) + 1, step):
            draw(n)
            time.sleep(step / speed)
    draw(len(g))
    st.caption("파란 선 = 탐지 점수(세션 적응형), 점선 = 임계(학습 30일 안에서만 결정), 주황 점 = 경고. "
               "아래 띠: 노랑 = 생산지시 교체 후, 초록 = 검사 대상, 빨강 = 시나리오 불량.")

# ---------------------------------------------------------------- 정책 비교
with tab_policy:
    n_seed = st.slider("반복 횟수 (시드)", 5, 40, 10, 5)
    tabs = [policy_table(simulate(prod, model, rate, rr_h, rr_o, startup, n_after, rand_k, s)[0]) for s in range(n_seed)]
    allt = pd.concat(tabs)
    m = allt.groupby("정책", sort=False).mean().reset_index()
    lo = allt.groupby("정책", sort=False)["검출 %"].quantile(0.05).to_numpy()
    hi = allt.groupby("정책", sort=False)["검출 %"].quantile(0.95).to_numpy()
    m["5%"], m["95%"] = lo, hi
    st.subheader(f"{prod} · {MODEL_KO.get(model, model)} · 시드 {n_seed}회 평균")
    cd = pd.DataFrame({"policy": m["정책"], "catch": m["검출 %"], "insp": m["검사량 %"], "lo": lo, "hi": hi})
    cd["label"] = [f"{c:.1f}% (검사 {i:.1f}%)" for c, i in zip(cd["catch"], cd["insp"])]
    ysc = alt.Y("policy:N", sort=list(POLICY_COLORS), title=None, axis=alt.Axis(labelLimit=260))
    bars = alt.Chart(cd).mark_bar(cornerRadiusEnd=4).encode(
        y=ysc, x=alt.X("catch:Q", title="불량 검출 % (시드 평균, 가는 선 = 5~95%)", scale=alt.Scale(domain=[0, 100])),
        color=alt.Color("policy:N", scale=alt.Scale(domain=list(POLICY_COLORS), range=list(POLICY_COLORS.values())), legend=None),
        tooltip=[alt.Tooltip("policy:N", title="정책"), alt.Tooltip("insp:Q", title="검사량 %", format=".1f"),
                 alt.Tooltip("catch:Q", title="검출 %", format=".1f")])
    err = alt.Chart(cd).mark_rule(color="#52514e", strokeWidth=1.5).encode(y=ysc, x="lo:Q", x2="hi:Q")
    lab = alt.Chart(cd).mark_text(align="left", dx=6, color="#52514e").encode(y=ysc, x="hi:Q", text="label:N")
    st.altair_chart((bars + err + lab).properties(height=200), use_container_width=True)
    st.dataframe(m.drop(columns=["5%", "95%"]).round(1), hide_index=True, use_container_width=True)
    st.info("P0는 P3와 같은 검사량의 무작위 검사입니다. 사이드바에서 '교체 후 상대위험'을 1로, '초기형'을 끄면 "
            "정책 이득이 대부분 사라집니다 → 이득의 근원은 생산지시 교체 직후 불량 집중이라는 가정이고, 현장 기록으로 확인해야 합니다.")

# ---------------------------------------------------------------- 검증 결과
with tab_bench:
    st.subheader("1. 시뮬레이터 현실성 기준 (생성/실측 비율, 0.5~2배면 통과)")
    g_ = pd.read_csv(DATA / "sim_gate.csv")
    st.dataframe(g_[["product", "sim", "G1_spread_ratio", "G3_jump_ratio", "G2_ae_ratio", "G2_iforest_ratio", "G2_speed_rule_ratio", "pass"]].round(2),
                 hide_index=True, use_container_width=True)
    st.caption("학습형 월드 모델은 되돌림·해상도 반올림 후 흔들림은 맞췄지만(1.0배) 급변·경고 패턴을 재현하지 못해 미통과 → 실측 재생형을 사용.")
    st.subheader("2. 실제 양품 오경보율과 불량 유형별 경고 (보간 = 제공 기간, 외삽 = 10/27~11/06)")
    e1 = pd.read_csv(DATA / "e1_falsealarm.csv").rename(columns={
        "product": "제품", "period": "구간", "model": "모델", "good_shots": "양품 샷", "undecided_%": "판정불가 %",
        "false_alarm_%": "오경보 %", "defects": "불량 샷", "defects_warned": "경고된 불량"}).replace({"interp": "보간", "extrap": "외삽"})
    st.dataframe(e1.round(2), hide_index=True, use_container_width=True)
    st.caption("RG3 외삽은 양품 14샷·판정불가 58%라 오경보율을 판단할 수 없습니다.")
    st.dataframe(pd.read_csv(DATA / "e1_by_reason.csv").pivot_table(index=["product", "period", "reason"], columns="model", values="warned", aggfunc="first"),
                 use_container_width=True)
    st.subheader("3. 고장 주입 감도 (실측 정상 세션 + 10/16 급변 패턴, ×1 = 실제 크기)")
    e2 = pd.read_csv(DATA / "e2_inject.csv")
    st.altair_chart(alt.Chart(e2).mark_line(point=alt.OverlayMarkDef(size=60, filled=True), strokeWidth=2).encode(
        x=alt.X("scale:O", title="주입 크기 (×10/16 사건)"), y=alt.Y("within2:Q", title="2샷 안 검출 비율", axis=alt.Axis(format="%")),
        color=alt.Color("model:N", scale=alt.Scale(domain=list(MODEL_KO)[:3], range=[BLUE, ORANGE, AQUA]), title="모델"),
        column=alt.Column("product:N", title=None), tooltip=["product", "model", "scale", alt.Tooltip("within2", format=".0%")]
    ).properties(width=300, height=220))
    st.caption("주의: 주입 패턴이 사출속도 +5.3 위주라 사출속도 규칙에 유리한 시험입니다. 감도는 실제 Recall이 아닙니다. "
               "가스는 공정값 흔적이 없어 주입할 패턴이 없습니다(실제 가스 33샷 중 경고 0~2).")

# ---------------------------------------------------------------- 파이프라인
with tab_about:
    st.markdown("""
### 현장 파이프라인
| 단계 | 입력 | 처리 | 출력 → 현장 조치 |
|---|---|---|---|
| ① 수집 | 사출기 24개 공정값, 생산지시(lot), 외기 습도 | 기록 해상도·단위 검문(전처리 P1~P13) | 정제 샷 흐름 |
| ② 샷 경고 | 정제 샷 | 탐지 모델 점수 ÷ 같은 세션 직전 30샷 중앙값 | 임계 초과 → 그 샷과 다음 2샷 검사 |
| ③ 운영 규칙 | 생산지시 교체 기록 | 교체 후 N샷 표시 | 교체 직후 전수/강화 검사 |
| ④ 위험 가중 | 습도(로트 위험 RR 1.30/SD) | 무작위 검사 비율 × RR^습도z | 습한 날 표본 검사 확대 |
| ⑤ 검사 대기열 | ②~④ | 사유별 우선순위 | 검사자 화면 |
| ⑥ 피드백 | 검사 결과 | 불량 유형 기록 → 재학습·규칙 검증 | 모델·규칙 갱신 |

### 최종 모델 연결 방법
```python
# bench/detectors.py
class FinalModel(Detector):
    name = "final"
    def _fit_scorer(self, Z):            # Z = 학습 기간 정상 샷 (표준화된 사이클 13변수)
        m = ...fit(Z)
        return lambda X: m.anomaly_score(X)   # 클수록 위험
REGISTRY["final"] = FinalModel
```
그 다음 `python -m bench.run --models=final`, `python -m bench.twin --models=final`, `python -m app.export_data`.
""")
