"""사출 공정 경보 콘솔 (현장 작업자 화면). 실행: streamlit run app/streamlit_app.py (첫 페이지)

설비별 상태 신호등 → 실시간 점수·경보선 → 경보 원인 후보 변수 → 검사 대기열(결과 입력·기록 내보내기) → 이벤트 기록 → 근무 요약.
데이터: CN7·RG3 실측 공정 흐름을 시간순으로 재생 (운영은 실측 기준). 가상 데이터·시뮬레이터 결과는 쓰지 않는다.
경보 모델: 팀 최종 AE 배포 설정 (run_final.py 경보 모델, 같은 세션 기준 비율 > holdout 99.5%). 점수·원인 후보는 app/export_data.py가 미리 계산.
검사 규칙: 시험장에서 검증한 운영 규칙(P3) — 경보 샷과 다음 2샷 + 냉간 기동·생산지시 교체 후 N샷 + 습도 가중 표본(기본 1% × 1.30^습도z).
분석·실험 결과(시뮬레이터, 검증 표)는 왼쪽 메뉴의 '분석·실험 보고서' 페이지 (app/report.py).
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(__file__).parent / "data"
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MFG_DATA_DIR", str(DATA))

import altair as alt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402


GREEN, AMBER, RED, GRAY, BLUE, INK2 = "#1f9d55", "#e0a100", "#d64545", "#8a8984", "#2a78d6", "#52514e"
LINES = {"CN7": "CN7 라인", "RG3": "RG3 라인"}
RH_RR = 1.30
RESULTS = ["대기", "양품", "가스", "미성형", "기타 불량"]
PRIORITY = {"모델 경보": 1, "기동·교체 후": 2, "습도 가중 표본": 3}
FEAT_KO = {
    "Injection_Time": "사출 시간", "Filling_Time": "충전 시간", "Plasticizing_Time": "계량 시간", "Cycle_Time": "사이클 시간",
    "Clamp_Close_Time": "형체 시간", "Cushion_Position": "쿠션 위치", "Plasticizing_Position": "계량 위치", "Clamp_Open_Position": "형개 위치",
    "Max_Injection_Speed": "최대 사출 속도", "Max_Screw_RPM": "최대 스크루 회전수", "Average_Screw_RPM": "평균 스크루 회전수",
    "Max_Injection_Pressure": "최대 사출 압력", "Max_Switch_Over_Pressure": "절환 압력", "Max_Back_Pressure": "최대 배압",
    "Average_Back_Pressure": "평균 배압", "Barrel_Temperature_1": "실린더 온도 1", "Barrel_Temperature_2": "실린더 온도 2",
    "Barrel_Temperature_3": "실린더 온도 3", "Barrel_Temperature_4": "실린더 온도 4", "Barrel_Temperature_5": "실린더 온도 5",
    "Barrel_Temperature_6": "실린더 온도 6", "Hopper_Temperature": "호퍼 온도", "Mold_Temperature_3": "금형 온도 3", "Mold_Temperature_4": "금형 온도 4"}

st.markdown("""<style>
.lamp{display:flex;align-items:center;gap:14px;padding:14px 16px;border-radius:12px;border:1px solid rgba(128,128,128,.25)}
.dot{width:46px;height:46px;border-radius:50%;flex:none;box-shadow:0 0 0 4px rgba(128,128,128,.12)}
.lt{font-size:1.35rem;font-weight:700;line-height:1.2}.ls{font-size:.85rem;opacity:.75}
.badge{display:inline-block;padding:2px 8px;border-radius:999px;font-size:.78rem;margin:2px 4px 0 0;border:1px solid rgba(128,128,128,.35)}
</style>""", unsafe_allow_html=True)


# ---------------------------------------------------------------- 데이터
@st.cache_data
def load():
    t = pd.read_csv(DATA / "timeline.csv.gz", parse_dates=["ts"])
    s = pd.read_csv(DATA / "final_scores.csv.gz", parse_dates=["ts"])[["product", "ts", "score_final_deploy"]]
    c = pd.read_csv(DATA / "final_causes.csv.gz", parse_dates=["ts"])
    thr = pd.read_csv(DATA / "final_thr.csv").query("model == 'final_deploy'").set_index("product")["thr"].to_dict()
    t = t.merge(s, on=["product", "ts"], how="left").merge(c, on=["product", "ts"], how="left")
    out = {}
    for p, g in t.groupby("product"):
        g = g.sort_values("ts").reset_index(drop=True)
        g["score"] = g["score_final_deploy"].replace([np.inf, -np.inf], np.nan)   # 기준 오차 0인 세션 초반 → 판정 보류
        g["warn"] = np.nan_to_num(g["score"].to_numpy(), nan=0.0) > thr[p]
        gap = g["ts"].diff().dt.total_seconds()
        new_sess = g["session"].ne(g["session"].shift())
        g["cold"] = new_sess & (gap.isna() | (gap > 7200))
        g["order"] = g["lot"].ne(g["lot"].shift()) & g["lot"].shift().notna()
        g["stop"] = new_sess & (gap > 1800) & ~g["cold"]
        restart = (g["cold"] | g["order"]).to_numpy()
        since = np.full(len(g), 10 ** 6)
        last = -1
        for i in range(len(g)):
            if restart[i]:
                last = i
            if last >= 0:
                since[i] = i - last
        g["since_restart"] = since
        g["restart_kind"] = np.where(g["order"], "생산지시 교체", "냉간 기동")
        g["restart_kind"] = g["restart_kind"].where(restart).ffill()
        g["u"] = np.random.default_rng(7 if p == "CN7" else 8).random(len(g))     # 표본 검사 추첨 (재생마다 같은 결과)
        g["date"] = g["ts"].dt.date
        out[p] = g
    return out, thr


def flags(g, startup_n, rand_rate):
    w = g["warn"].to_numpy()
    alarm = w | np.r_[False, w[:-1]] | np.r_[False, False, w[:-2]]
    start = g["since_restart"].to_numpy() < startup_n
    samp = g["u"].to_numpy() < rand_rate * RH_RR ** g["rh"].fillna(0).to_numpy()
    reason = np.select([alarm, start, samp], ["모델 경보", "기동·교체 후", "습도 가중 표본"], "")
    return reason


def lamp(color, title, sub):
    return f'<div class="lamp"><div class="dot" style="background:{color}"></div><div><div class="lt">{title}</div><div class="ls">{sub}</div></div></div>'


def cause_text(r, k=3):
    if pd.isna(r.get("cause_1")):
        return "—"
    parts = []
    for j in range(1, k + 1):
        name = FEAT_KO.get(r[f"cause_{j}"], r[f"cause_{j}"])
        parts.append(f"{name} {'↑' if r[f'sign_{j}'] > 0 else '↓'} {r[f'share_{j}']:.0f}%")
    return " · ".join(parts)


data, THR = load()
st.session_state.setdefault("results", {})
st.session_state.setdefault("playing", False)

# ---------------------------------------------------------------- 운영 설정
with st.sidebar:
    st.header("운영 설정")
    startup_n = st.slider("기동·교체 후 검사 샷 수", 0, 60, 30, 5)
    rand_pct = st.slider("표본 검사 기본 비율 (%)", 0.0, 5.0, 1.0, 0.5, help="그날 습도 z만큼 × 1.30^z 배로 조정")
    show_label = st.toggle("실제 라벨 보기 (검증용)", False, help="재생 데이터에 기록된 실제 불량 표시. 현장 운영에서는 끔")
    st.divider()
    st.caption(f"경보 모델: 팀 최종 AE (배포 설정)\n\n경보선(같은 세션 기준 비율): CN7 {THR['CN7']:.2f} · RG3 {THR['RG3']:.2f}")
    st.caption("데이터: CN7·RG3 실측 공정 흐름 재생 (2020-03 ~ 2020-11)")

for p in data:
    data[p]["insp"] = flags(data[p], startup_n, rand_pct / 100)

# 날짜: 두 라인 중 하나라도 가동한 날. 기본 = 경보·라벨이 많은 날
days = pd.concat([g.groupby("date").agg(shots=("ts", "size"), warns=("warn", "sum"), bad=("y", lambda x: int((x == 1).sum())))
                  .assign(product=p) for p, g in data.items()]).reset_index()
dsum = days.groupby("date").agg(shots=("shots", "sum"), warns=("warns", "sum"), bad=("bad", "sum"), lines=("product", lambda x: ", ".join(x)))
dsum = dsum[dsum["shots"] >= 200]
d_labels = {d: f"{d:%Y-%m-%d} · {r.lines} · {r.shots:,}샷 · 경보 {r.warns}" + (f" · 라벨 불량 {r.bad}" if show_label and r.bad else "")
            for d, r in dsum.iterrows()}

top = st.columns([3, 3, 2, 2])
top[0].markdown("### 🚨 사출 공정 경보 콘솔")
day = top[1].selectbox("운영일", list(d_labels), index=list(d_labels).index(dsum.eval("warns + 5 * bad").idxmax()), format_func=d_labels.get)
speed = top[2].select_slider("재생 속도", [30, 60, 180, 600, 1800], value=180, format_func=lambda x: f"×{x}")
today = {p: g[g["date"] == day] for p, g in data.items()}
t0 = min(g["ts"].min() for g in today.values() if len(g))
t1 = max(g["ts"].max() for g in today.values() if len(g))
if st.session_state.get("day") != day:
    st.session_state.update(day=day, clock=t0 + pd.Timedelta(minutes=30), playing=False)
with top[3]:
    st.write("")
    b = st.columns(3)
    if b[0].button("⏸" if st.session_state.playing else "▶", use_container_width=True, help="재생 / 일시정지"):
        st.session_state.playing = not st.session_state.playing
        st.rerun()
    if b[1].button("⏭", use_container_width=True, help="다음 경보로 이동"):
        nxt = [g.loc[(g["ts"] > st.session_state.clock) & g["warn"], "ts"].min() for g in today.values() if len(g)]
        nxt = [x for x in nxt if pd.notna(x)]
        if nxt:
            st.session_state.clock = min(nxt) + pd.Timedelta(seconds=1)
    if b[2].button("⏮", use_container_width=True, help="그날 처음으로"):
        st.session_state.clock = t0


# ---------------------------------------------------------------- 실시간 화면 (재생 중 1초마다 갱신)
@st.fragment(run_every=1.0 if st.session_state.playing else None)
def live():
    if st.session_state.playing:
        st.session_state.clock = min(st.session_state.clock + pd.Timedelta(seconds=speed), t1)
        if st.session_state.clock >= t1:
            st.session_state.playing = False
    clock = st.session_state.clock
    st.progress(float((clock - t0) / max(t1 - t0, pd.Timedelta(seconds=1))), text=f"현재 시각 {clock:%Y-%m-%d %H:%M:%S}")

    # 설비 상태 카드
    cols = st.columns(len(today))
    for col, (p, g) in zip(cols, today.items()):
        h = g[g["ts"] <= clock]
        with col:
            if not len(h):
                st.markdown(lamp(GRAY, f"{LINES[p]} · 가동 전", "오늘 아직 생산 기록 없음"), unsafe_allow_html=True)
                continue
            cur = h.iloc[-1]
            idle = (clock - cur["ts"]).total_seconds() > 1800
            recent_warn = h["warn"].tail(3).any()
            in_start = cur["since_restart"] < startup_n
            pend = sum(1 for k in h.loc[h["insp"] != "", "ts"] if st.session_state.results.get(f"{p}|{k}", "대기") == "대기")
            if idle:
                c, t_, sub = GRAY, "정지", f"마지막 샷 {cur['ts']:%H:%M}"
            elif recent_warn:
                c, t_, sub = RED, "경보 — 검사 필요", f"원인 후보: {cause_text(h[h['warn']].iloc[-1])}"
            elif in_start:
                c, t_, sub = AMBER, "주의 — 기동·교체 직후", f"{cur['restart_kind']} 후 {int(cur['since_restart']) + 1}샷째 (검사 구간 {startup_n}샷)"
            else:
                c, t_, sub = GREEN, "정상", f"점수 {cur['score']:.2f} / 경보선 {THR[p]:.2f}" if pd.notna(cur["score"]) else "세션 초반 (기준 샷 모으는 중)"
            st.markdown(lamp(c, f"{LINES[p]} · {t_}", sub), unsafe_allow_html=True)
            rh = float(cur["rh"]) if pd.notna(cur["rh"]) else 0.0
            badges = [f"습도 z {rh:+.1f} → 표본 ×{RH_RR ** rh:.2f}", f"생산지시 {cur['lot']}"]
            st.markdown("".join(f'<span class="badge">{x}</span>' for x in badges), unsafe_allow_html=True)
            m = st.columns(4)
            m[0].metric("오늘 샷", f"{len(h):,}")
            m[1].metric("경보", int(h["warn"].sum()))
            m[2].metric("검사 대기", pend)
            m[3].metric("검사율", f"{100 * (h['insp'] != '').mean():.1f}%")

    # 추이와 원인
    p = st.radio("상세 보기", [p for p in today if len(today[p])], format_func=LINES.get, horizontal=True, key="detail")
    h = today[p][today[p]["ts"] <= clock].tail(200).copy()
    if not len(h):
        return
    h["n"] = np.arange(len(h))
    left, right = st.columns([3, 2])
    with left:
        x = alt.X("ts:T", title=None, axis=alt.Axis(format="%H:%M"))
        base = alt.Chart(h).encode(x=x)
        y = alt.Y("score:Q", title="경보 점수 (같은 세션 기준 비율)", scale=alt.Scale(type="symlog"))
        band = alt.Chart(h[h["since_restart"] < startup_n]).mark_tick(color=AMBER, thickness=3, opacity=0.6).encode(x=x, y=alt.value(4))
        layers = [band, base.mark_line(color=BLUE, strokeWidth=2).encode(y=y, tooltip=[alt.Tooltip("ts:T", format="%H:%M:%S"), alt.Tooltip("score:Q", format=".2f")]),
                  alt.Chart(pd.DataFrame({"thr": [THR[p]]})).mark_rule(color=RED, strokeDash=[5, 4]).encode(y="thr:Q"),
                  base.transform_filter("datum.warn").mark_point(color=RED, size=90, filled=True, stroke="white", strokeWidth=2).encode(y=y)]
        if show_label and (h["y"] == 1).any():
            layers.append(alt.Chart(h[h["y"] == 1]).mark_point(shape="cross", color=INK2, size=110).encode(x=x, y=y, tooltip=["reason:N"]))
        st.altair_chart(alt.layer(*layers).properties(height=260, title=f"{LINES[p]} 최근 {len(h)}샷 (빨간 점선 = 경보선, 노란 표시 = 기동·교체 후 검사 구간)"),
                        use_container_width=True)
    with right:
        w = h[h["warn"]]
        r = w.iloc[-1] if len(w) else h.iloc[-1]
        st.markdown(f"**원인 후보** — {'최근 경보' if len(w) else '현재 샷'} {r['ts']:%H:%M:%S}")
        g_all = data[p]
        sess = g_all[(g_all["session"] == r["session"]) & (g_all["ts"] < r["ts"])].tail(30)
        rows = []
        for j in (1, 2, 3):
            v = r.get(f"cause_{j}")
            if pd.isna(v):
                continue
            med = sess[v].median() if len(sess) else np.nan
            mad = 1.4826 * (sess[v] - med).abs().median() if len(sess) else np.nan
            rows.append({"변수": f"{FEAT_KO.get(v, v)} {'↑' if r[f'sign_{j}'] > 0 else '↓'}", "이상 비중": f"{r[f'share_{j}']:.0f}%",
                         "현재값": r[v], "직전 30샷 중앙값": med})
        if rows:
            st.dataframe(pd.DataFrame(rows).round(2), hide_index=True, use_container_width=True,
                         column_config={"변수": st.column_config.TextColumn(width="medium")})
            v = r["cause_1"]
            st.altair_chart(alt.Chart(h).mark_line(color=INK2, strokeWidth=1.5).encode(
                x=alt.X("ts:T", title=None, axis=alt.Axis(format="%H:%M")), y=alt.Y(f"{v}:Q", title=FEAT_KO.get(v, v), scale=alt.Scale(zero=False)),
                tooltip=[alt.Tooltip("ts:T", format="%H:%M:%S"), alt.Tooltip(f"{v}:Q", format=".2f")]).properties(height=150),
                use_container_width=True)
            st.caption("이상 비중 = 이 샷이 평소와 다른 정도 중 그 변수가 차지하는 비율(변수별 재구성 오차를 이 라인의 평소 수준으로 나눠 합한 것 대비). "
                       "↑·↓ = 모델이 예상한 값보다 높음·낮음. 원인 확정이 아니라 점검 순서 제안입니다.")
        else:
            st.caption("세션 초반이라 원인 후보를 계산할 기준이 부족합니다.")

    # 이벤트 기록
    ev = []
    for q, g in today.items():
        hh = g[g["ts"] <= clock]
        for _, rr in hh[hh["warn"]].iterrows():
            ev.append({"시각": rr["ts"], "라인": LINES[q], "이벤트": "🔴 경보", "내용": cause_text(rr)})
        for _, rr in hh[hh["order"]].iterrows():
            ev.append({"시각": rr["ts"], "라인": LINES[q], "이벤트": "🟡 생산지시 교체", "내용": f"{rr['lot']} → 이후 {startup_n}샷 검사"})
        for _, rr in hh[hh["cold"]].iterrows():
            ev.append({"시각": rr["ts"], "라인": LINES[q], "이벤트": "🟡 냉간 기동", "내용": f"2시간 이상 정지 후 재가동 → 이후 {startup_n}샷 검사"})
        for _, rr in hh[hh["stop"]].iterrows():
            ev.append({"시각": rr["ts"], "라인": LINES[q], "이벤트": "⚪ 재가동", "내용": "30분 이상 정지 후"})
    st.markdown("**이벤트 기록** (최신순)")
    if ev:
        st.dataframe(pd.DataFrame(ev).sort_values("시각", ascending=False).head(12), hide_index=True, use_container_width=True,
                     column_config={"시각": st.column_config.DatetimeColumn(format="HH:mm:ss")})
    else:
        st.caption("아직 이벤트가 없습니다.")
    if st.session_state.playing:
        st.caption("재생 중입니다. 검사 결과를 입력하려면 ⏸ 일시정지하세요.")


live()

# ---------------------------------------------------------------- 검사 대기열 (일시정지 중 입력)
clock = st.session_state.clock
st.divider()
st.subheader("검사 대기열")
q = []
for p, g in today.items():
    hh = g[(g["ts"] <= clock) & (g["insp"] != "")]
    for _, r in hh.iterrows():
        key = f"{p}|{r['ts']}"
        row = {"key": key, "시각": r["ts"], "라인": LINES[p], "사유": r["insp"], "우선": PRIORITY[r["insp"]],
               "원인 후보": cause_text(r) if r["insp"] == "모델 경보" else "", "검사 결과": st.session_state.results.get(key, "대기")}
        if show_label:
            row["실제 라벨"] = (r["reason"] if isinstance(r["reason"], str) else "불량") if r["y"] == 1 else ("양품" if r["y"] == 0 else "라벨 없음")
        q.append(row)
if q:
    Q = pd.DataFrame(q)
    only_pending = st.toggle("대기 중인 것만", True)
    V = Q[Q["검사 결과"] == "대기"] if only_pending else Q
    V = V.sort_values(["우선", "시각"], ascending=[True, False]).head(60)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("검사 대상 (오늘 누적)", len(Q))
    c2.metric("대기", int((Q["검사 결과"] == "대기").sum()))
    c3.metric("검사 완료", int((Q["검사 결과"] != "대기").sum()))
    c4.metric("발견 불량", int(Q["검사 결과"].isin(RESULTS[2:]).sum()))
    if st.session_state.playing:
        st.dataframe(V.drop(columns=["key", "우선"]), hide_index=True, use_container_width=True,
                     column_config={"시각": st.column_config.DatetimeColumn(format="HH:mm:ss")})
    else:
        ed = st.data_editor(V.drop(columns=["우선"]), hide_index=True, use_container_width=True, key=f"ed_{day}",
                            disabled=[c for c in V.columns if c != "검사 결과"],
                            column_config={"key": None, "시각": st.column_config.DatetimeColumn(format="HH:mm:ss"),
                                           "검사 결과": st.column_config.SelectboxColumn(options=RESULTS, required=True)})
        changed = False
        for k, v in zip(ed["key"], ed["검사 결과"]):
            if st.session_state.results.get(k, "대기") != v:
                st.session_state.results[k] = v
                changed = True
        if changed:
            st.rerun()
    log = pd.DataFrame([{"라인": k.split("|")[0], "시각": k.split("|")[1], "검사 결과": v} for k, v in st.session_state.results.items() if v != "대기"])
    st.download_button("검사 기록 내보내기 (CSV)", log.to_csv(index=False).encode("utf-8-sig"), f"inspection_{day}.csv", "text/csv", disabled=log.empty)
else:
    st.caption("아직 검사 대상이 없습니다.")

with st.expander("이 화면의 규칙과 근거"):
    st.markdown(f"""
- **경보:** 팀 최종 AE(배포 설정)의 같은 세션 기준 비율이 경보선(holdout 99.5% 분위)을 넘으면 경보. 그 샷과 다음 2샷을 검사합니다.
- **기동·교체 후 검사:** 2시간 이상 정지 후 재가동하거나 생산지시가 바뀌면 이후 {startup_n}샷을 검사합니다. 교체 직후 50샷에 공정 급변의 42%가 몰립니다.
- **습도 가중 표본:** 기본 {rand_pct:.1f}%에 그날 습도 z만큼 1.30^z배를 곱합니다(다른 제품 694로트에서 습도 1SD당 불량 1.30배).
- **이 규칙의 근거:** 시뮬레이터 시험장에서 같은 검사량 무작위 검사보다 +13~19%p 더 찾았고, 메커니즘 불확실성을 넣어도 하한 +7.6%p였습니다(분석·실험 보고서 페이지).
- **신호등:** 🔴 최근 3샷 안 경보 · 🟡 기동·교체 후 검사 구간 · 🟢 정상 · ⚪ 30분 이상 생산 기록 없음.
- **원인 후보:** 경보 샷에서 이 라인의 평소 수준보다 재구성 오차가 크게 벌어진 변수 순서입니다. 원인 확정이 아니라 점검 순서 제안입니다.
""")
