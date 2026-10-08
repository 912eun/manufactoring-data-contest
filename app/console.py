"""사출 공정 경보 콘솔 (현장 작업자 화면). 실행: streamlit run app/streamlit_app.py (첫 페이지)

화면 가운데 = 사출성형기 측면도. 공정값 24개를 기계 부위와 공정 단계에 연결해, 어느 부위·어느 단계에서 평소와 달라졌는지 색으로 보여 준다.
  부위 색   : 센서마다 같은 세션 직전 30샷 대비 로버스트 z (|z| ≥ 3 주의, ≥ 6 이상). 기준폭 = max(IQR/1.349, 기록 해상도 × 2)
  경보      : 팀 최종 AE 배포 설정(run_final.py 경보 모델, 같은 세션 기준 비율 > holdout 99.5%). 경보 시 AE 원인 후보 부위에 ①②③
  검사 규칙 : 시험장에서 검증한 운영 규칙(P3) — 경보 샷과 다음 2샷 + 냉간 기동·생산지시 교체 후 N샷 + 습도 가중 표본(기본 1% × 1.30^습도z)
데이터: CN7·RG3 실측 공정 흐름을 시간순으로 재생 (운영은 실측 기준). 점수·원인 후보는 app/export_data.py가 미리 계산.
실린더 구역 번호: 1구역이 노즐 쪽(설정 온도가 1구역 285°C → 6구역 235°C로 낮아짐, 호퍼 쪽이 가장 낮음).
분석·실험 결과(시뮬레이터, 검증 표)는 '분석·실험 보고서' 페이지 (app/report.py).
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(__file__).parent / "data"
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MFG_DATA_DIR", str(DATA))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
import streamlit.components.v1 as components  # noqa: E402

FEATS = ['Injection_Time', 'Filling_Time', 'Plasticizing_Time', 'Cycle_Time', 'Clamp_Close_Time', 'Cushion_Position', 'Plasticizing_Position',
         'Clamp_Open_Position', 'Max_Injection_Speed', 'Max_Screw_RPM', 'Average_Screw_RPM', 'Max_Injection_Pressure', 'Max_Switch_Over_Pressure',
         'Max_Back_Pressure', 'Average_Back_Pressure', 'Barrel_Temperature_1', 'Barrel_Temperature_2', 'Barrel_Temperature_3', 'Barrel_Temperature_4',
         'Barrel_Temperature_5', 'Barrel_Temperature_6', 'Hopper_Temperature', 'Mold_Temperature_3', 'Mold_Temperature_4']
KO = {"Injection_Time": "사출 시간", "Filling_Time": "충전 시간", "Plasticizing_Time": "계량 시간", "Cycle_Time": "사이클 시간",
      "Clamp_Close_Time": "형체 시간", "Cushion_Position": "쿠션 위치", "Plasticizing_Position": "계량 위치", "Clamp_Open_Position": "형개 위치",
      "Max_Injection_Speed": "최대 사출 속도", "Max_Screw_RPM": "최대 스크루 회전수", "Average_Screw_RPM": "평균 스크루 회전수",
      "Max_Injection_Pressure": "최대 사출 압력", "Max_Switch_Over_Pressure": "절환 압력", "Max_Back_Pressure": "최대 배압",
      "Average_Back_Pressure": "평균 배압", "Hopper_Temperature": "호퍼 온도", "Mold_Temperature_3": "금형 온도 3", "Mold_Temperature_4": "금형 온도 4",
      **{f"Barrel_Temperature_{i}": f"실린더 {i}구역 온도" for i in range(1, 7)}}
PARTS = {   # 기계 부위 → 공정값
    "clamp": ("형체부", ["Clamp_Close_Time", "Clamp_Open_Position"]),
    "mold": ("금형", ["Mold_Temperature_3", "Mold_Temperature_4"]),
    **{f"b{i}": (f"실린더 {i}구역", [f"Barrel_Temperature_{i}"]) for i in range(1, 7)},
    "hopper": ("호퍼", ["Hopper_Temperature"]),
    "screw": ("스크루 구동·계량", ["Plasticizing_Time", "Plasticizing_Position", "Max_Screw_RPM", "Average_Screw_RPM", "Max_Back_Pressure",
                               "Average_Back_Pressure", "Cushion_Position"]),
    "inject": ("사출 실린더", ["Max_Injection_Speed", "Max_Injection_Pressure", "Max_Switch_Over_Pressure", "Injection_Time", "Filling_Time"]),
    "cycle": ("사이클", ["Cycle_Time"]),
}
STAGES = [   # 공정 단계 → 공정값 (한 사이클 순서)
    ("형체", ["Clamp_Close_Time"]),
    ("사출·충전", ["Injection_Time", "Filling_Time", "Max_Injection_Speed", "Max_Injection_Pressure"]),
    ("절환·보압", ["Max_Switch_Over_Pressure", "Cushion_Position"]),
    ("계량(가소화)", ["Plasticizing_Time", "Plasticizing_Position", "Max_Screw_RPM", "Average_Screw_RPM", "Max_Back_Pressure",
                  "Average_Back_Pressure", "Hopper_Temperature"] + [f"Barrel_Temperature_{i}" for i in range(1, 7)]),
    ("냉각", ["Mold_Temperature_3", "Mold_Temperature_4"]),
    ("형개·취출", ["Clamp_Open_Position"]),
]
LEVEL_COLOR = {0: "#cfe8d6", 1: "#f6d77a", 2: "#ef8a80"}
LEVEL_STROKE = {0: "#3f8f5a", 1: "#b8860b", 2: "#c0392b"}
LEVEL_KO = {0: "정상", 1: "주의", 2: "이상"}
LAMP = {"경보": "#d64545", "주의": "#e0a100", "정상": "#1f9d55", "정지": "#8a8984", "가동 전": "#8a8984"}
LINES = {"CN7": "CN7 라인", "RG3": "RG3 라인"}
RH_RR = 1.30
RESULTS = ["대기", "양품", "가스", "미성형", "기타 불량"]
PRIORITY = {"모델 경보": 1, "기동·교체 후": 2, "습도 가중 표본": 3}
Z_WARN, Z_BAD = 3.0, 6.0

st.markdown("""<style>
.card{padding:10px 14px;border-radius:12px;border:1px solid rgba(128,128,128,.28);display:flex;gap:12px;align-items:center}
.dot{width:30px;height:30px;border-radius:50%;flex:none}
.ct{font-weight:700;font-size:1.05rem}.cs{font-size:.8rem;opacity:.75}
</style>""", unsafe_allow_html=True)


# ---------------------------------------------------------------- 데이터
@st.cache_data
def load():
    t = pd.read_csv(DATA / "timeline.csv.gz", parse_dates=["ts"])
    s = pd.read_csv(DATA / "final_scores.csv.gz", parse_dates=["ts"])[["product", "ts", "score_final_deploy"]]
    c = pd.read_csv(DATA / "final_causes.csv.gz", parse_dates=["ts"])
    thr = pd.read_csv(DATA / "final_thr.csv").query("model == 'final_deploy'").set_index("product")["thr"].to_dict()
    t = t.merge(s, on=["product", "ts"], how="left").merge(c, on=["product", "ts"], how="left")
    res = {}
    for f in FEATS:
        u = np.unique(np.round(t[f].dropna().to_numpy(), 3))
        d = np.diff(u)
        res[f] = float(d[d > 0].min()) if (d > 0).any() else 0.01
    out = {}
    for p, g in t.groupby("product"):
        g = g.sort_values("ts").reset_index(drop=True)
        g["score"] = g["score_final_deploy"].replace([np.inf, -np.inf], np.nan)
        g["warn"] = np.nan_to_num(g["score"].to_numpy(), nan=0.0) > thr[p]
        # 센서별 로버스트 z: 같은 세션 직전 30샷(최소 10샷) 중앙값·IQR
        roll = g.groupby("session")[FEATS].rolling(30, min_periods=10)
        med = roll.median().shift(1).reset_index(level=0, drop=True).sort_index()
        iqr = (roll.quantile(0.75) - roll.quantile(0.25)).shift(1).reset_index(level=0, drop=True).sort_index()
        first = g["session"].ne(g["session"].shift())
        med[first], iqr[first] = np.nan, np.nan                        # shift가 세션을 넘지 않게
        scale = (iqr / 1.349).clip(lower=pd.Series({f: 2 * res[f] for f in FEATS}), axis=1)
        z = (g[FEATS] - med) / scale
        for f in FEATS:
            g[f"z_{f}"], g[f"med_{f}"] = z[f], med[f]
        gap = g["ts"].diff().dt.total_seconds()
        g["cold"] = first & (gap.isna() | (gap > 7200))
        g["order"] = g["lot"].ne(g["lot"].shift()) & g["lot"].shift().notna()
        g["stop"] = first & (gap > 1800) & ~g["cold"]
        restart = (g["cold"] | g["order"]).to_numpy()
        idx = np.where(restart, np.arange(len(g)), -1)
        last = np.maximum.accumulate(idx)
        g["since_restart"] = np.where(last >= 0, np.arange(len(g)) - last, 10 ** 6)
        g["restart_kind"] = pd.Series(np.where(g["order"], "생산지시 교체", "냉간 기동")).where(restart).ffill()
        g["u"] = np.random.default_rng(7 if p == "CN7" else 8).random(len(g))
        g["date"] = g["ts"].dt.date
        out[p] = g
    return out, thr


def insp_reason(g, startup_n, rand_rate):
    w = g["warn"].to_numpy()
    alarm = w | np.r_[False, w[:-1]] | np.r_[False, False, w[:-2]]
    start = g["since_restart"].to_numpy() < startup_n
    samp = g["u"].to_numpy() < rand_rate * RH_RR ** g["rh"].fillna(0).to_numpy()
    return np.select([alarm, start, samp], ["모델 경보", "기동·교체 후", "습도 가중 표본"], "")


def var_level(r, f):
    z = r.get(f"z_{f}")
    if pd.isna(z):
        return 0, np.nan
    a = abs(z)
    return (2 if a >= Z_BAD else 1 if a >= Z_WARN else 0), z


def ae_ranks(r):
    if not r["warn"] or pd.isna(r.get("cause_1")):
        return {}
    return {r[f"cause_{j}"]: j for j in (1, 2, 3)}


def fmt(v):
    return "—" if pd.isna(v) else (f"{v:.2f}" if abs(v) < 100 else f"{v:.1f}")


def machine_svg(r, status):
    """측면도 SVG. r = 표시할 샷 (Series)."""
    ranks = ae_ranks(r)
    state = {}
    for k, (name, vs) in PARTS.items():
        lv, tips, rk = 0, [], []
        for f in vs:
            l_, z = var_level(r, f)
            if f in ranks:
                l_ = max(l_, 1)
                rk.append(ranks[f])
            lv = max(lv, l_)
            tips.append(f"{KO[f]}: {fmt(r[f])} (평소 {fmt(r.get('med_' + f))}, z {z:+.1f})" if pd.notna(z) else f"{KO[f]}: {fmt(r[f])}")
        state[k] = (lv, name + " — " + LEVEL_KO[lv] + "\n" + "\n".join(tips), rk)

    def part(k, shape):
        lv, tip, rk = state[k]
        return f'<g class="pt"><title>{tip}</title>{shape.format(fill=LEVEL_COLOR[lv], stroke=LEVEL_STROKE[lv])}</g>'

    def badge(k, x, y):
        rk = sorted(state[k][2])
        if not rk:
            return ""
        txt = "".join("①②③"[i - 1] for i in rk)
        w = 22 + 16 * (len(rk) - 1)
        return (f'<g><rect x="{x - w / 2}" y="{y - 13}" width="{w}" height="26" rx="13" fill="#c0392b"/>'
                f'<text x="{x}" y="{y + 6}" text-anchor="middle" font-size="17" font-weight="700" fill="#fff">{txt}</text></g>')

    def label(k, x, y, anchor="middle"):
        lv = state[k][0]
        name = PARTS[k][0]
        return (f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="16" font-weight="700" fill="#2b2b2a">{name}</text>'
                f'<text x="{x}" y="{y + 19}" text-anchor="{anchor}" font-size="15" font-weight="700" fill="{LEVEL_STROKE[lv]}">{LEVEL_KO[lv]}</text>')

    # 공정 단계 띠
    chips = []
    w_, x0 = 150, 30
    for i, (sname, vs) in enumerate(STAGES):
        lv = 0
        for f in vs:
            l_, _ = var_level(r, f)
            lv = max(lv, max(l_, 1) if f in ranks else l_)
        x = x0 + i * (w_ + 12)
        chips.append(f'<g><title>{sname}: ' + ", ".join(KO[f] for f in vs) + f'</title><rect x="{x}" y="14" width="{w_}" height="34" rx="17" fill="{LEVEL_COLOR[lv]}" stroke="{LEVEL_STROKE[lv]}" stroke-width="{3 if lv else 1.5}"/>'
                     f'<text x="{x + w_ / 2}" y="37" text-anchor="middle" font-size="16" font-weight="700" fill="#2b2b2a">{sname}</text></g>')
        if i < len(STAGES) - 1:
            chips.append(f'<path d="M{x + w_ + 2} 31 l8 0" stroke="#8a8984" stroke-width="2" marker-end="url(#ar)"/>')
    barrel = "".join(part(f"b{i}", f'<rect x="{352 + (i - 1) * 66}" y="196" width="64" height="46" fill="{{fill}}" stroke="{{stroke}}" stroke-width="2"/>')
                     + f'<text x="{384 + (i - 1) * 66}" y="225" text-anchor="middle" font-size="16" font-weight="700" fill="#2b2b2a">{i}</text>' for i in range(1, 7))
    barrel_badges = "".join(badge(f"b{i}", 384 + (i - 1) * 66, 186) for i in range(1, 7))
    cyc_lv = state["cycle"][0]
    head = {"경보": "#d64545", "주의": "#e0a100", "정상": "#1f9d55"}.get(status, "#8a8984")
    return f'''
<svg viewBox="0 0 1000 440" xmlns="http://www.w3.org/2000/svg" style="width:100%;height:auto;font-family:-apple-system,'Apple SD Gothic Neo','Noto Sans KR',sans-serif">
<defs><marker id="ar" markerWidth="8" markerHeight="8" refX="6" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#8a8984"/></marker>
<pattern id="hz" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><line x1="0" y1="0" x2="0" y2="8" stroke="#c9c7c2" stroke-width="2"/></pattern></defs>
<rect x="0" y="0" width="1000" height="440" rx="16" fill="#fbfaf8" stroke="{head}" stroke-width="4"/>
{"".join(chips)}
<text x="30" y="76" font-size="14" fill="#6b6a66">공정 단계 (한 사이클) — 색: 그 단계 공정값이 평소와 다른 정도</text>
<!-- 기계 몸체 -->
<rect x="20" y="330" width="960" height="34" rx="6" fill="url(#hz)" stroke="#9a988f"/>
<rect x="60" y="300" width="30" height="30" fill="#d9d7d1"/><rect x="900" y="300" width="30" height="30" fill="#d9d7d1"/>
<!-- 형체부 -->
{part("clamp", '<rect x="30" y="170" width="92" height="96" rx="8" fill="{fill}" stroke="{stroke}" stroke-width="2"/><rect x="150" y="136" width="24" height="164" fill="{fill}" stroke="{stroke}" stroke-width="2"/>')}
<line x1="122" y1="160" x2="312" y2="160" stroke="#9a988f" stroke-width="5"/><line x1="122" y1="276" x2="312" y2="276" stroke="#9a988f" stroke-width="5"/>
<rect x="122" y="208" width="28" height="20" fill="#b9b7b0"/>
{label("clamp", 76, 290)}{badge("clamp", 118, 168)}
<!-- 금형 -->
{part("mold", '<rect x="180" y="168" width="48" height="100" fill="{fill}" stroke="{stroke}" stroke-width="2"/><rect x="230" y="168" width="48" height="100" fill="{fill}" stroke="{stroke}" stroke-width="2"/>')}
<path d="M218 200 h22 v36 h-22 z" fill="#fbfaf8" stroke="#6b6a66" stroke-dasharray="3 2"/>
{label("mold", 229, 112)}{badge("mold", 272, 160)}
<rect x="284" y="136" width="24" height="164" fill="#d9d7d1" stroke="#9a988f" stroke-width="2"/>
<!-- 노즐·실린더 -->
<path d="M308 212 L352 204 L352 234 L308 226 z" fill="#d9d7d1" stroke="#9a988f" stroke-width="2"/>
{barrel}{barrel_badges}
<line x1="356" y1="219" x2="744" y2="219" stroke="#6b6a66" stroke-width="2" stroke-dasharray="10 6"/>
<text x="550" y="272" text-anchor="middle" font-size="16" font-weight="700" fill="#2b2b2a">가열 실린더 (1구역 = 노즐 쪽)</text>
<!-- 호퍼 -->
{part("hopper", '<path d="M690 90 L770 90 L748 160 L712 160 z" fill="{fill}" stroke="{stroke}" stroke-width="2"/><rect x="718" y="160" width="24" height="36" fill="{fill}" stroke="{stroke}" stroke-width="2"/>')}
{label("hopper", 802, 112, "start")}{badge("hopper", 770, 92)}
<!-- 스크루 구동·계량 -->
{part("screw", '<rect x="752" y="174" width="112" height="92" rx="8" fill="{fill}" stroke="{stroke}" stroke-width="2"/>')}
<circle cx="808" cy="220" r="22" fill="none" stroke="#6b6a66" stroke-width="2"/><path d="M808 198 v44 M786 220 h44" stroke="#6b6a66"/>
{label("screw", 808, 290)}{badge("screw", 860, 178)}
<!-- 사출 실린더 -->
{part("inject", '<rect x="868" y="184" width="100" height="72" rx="8" fill="{fill}" stroke="{stroke}" stroke-width="2"/>')}
<rect x="868" y="212" width="30" height="16" fill="#b9b7b0"/>
{label("inject", 918, 290)}{badge("inject", 964, 188)}
<!-- 사이클 -->
<g><title>{state["cycle"][1]}</title><rect x="860" y="96" width="118" height="46" rx="10" fill="{LEVEL_COLOR[cyc_lv]}" stroke="{LEVEL_STROKE[cyc_lv]}" stroke-width="2"/>
<text x="919" y="114" text-anchor="middle" font-size="14" fill="#2b2b2a">사이클 시간</text><text x="919" y="134" text-anchor="middle" font-size="16" font-weight="700" fill="#2b2b2a">{fmt(r["Cycle_Time"])} s</text></g>{badge("cycle", 976, 96)}
<text x="30" y="420" font-size="14" fill="#6b6a66">부위 색: 같은 세션 직전 30샷 대비 |z| ≥ {Z_WARN:.0f} 주의 · ≥ {Z_BAD:.0f} 이상   ①②③ = 최종 AE 경보의 원인 후보 순위   마우스를 올리면 값 표시</text>
</svg>'''


data, THR = load()
st.session_state.setdefault("results", {})
st.session_state.setdefault("playing", False)

with st.sidebar:
    st.header("운영 설정")
    startup_n = st.slider("기동·교체 후 검사 샷 수", 0, 60, 30, 5)
    rand_pct = st.slider("표본 검사 기본 비율 (%)", 0.0, 5.0, 1.0, 0.5, help="그날 습도 z만큼 × 1.30^z 배로 조정")
    show_label = st.toggle("실제 라벨 보기 (검증용)", False, help="재생 데이터에 기록된 실제 불량 표시. 현장 운영에서는 끔")
    st.divider()
    st.caption(f"경보 모델: 팀 최종 AE (배포 설정)\n\n경보선: CN7 {THR['CN7']:.2f} · RG3 {THR['RG3']:.2f}")
    st.caption("데이터: CN7·RG3 실측 공정 흐름 재생 (2020-03 ~ 2020-11)")

for p in data:
    data[p]["insp"] = insp_reason(data[p], startup_n, rand_pct / 100)

days = pd.concat([g.groupby("date").agg(shots=("ts", "size"), warns=("warn", "sum"), bad=("y", lambda x: int((x == 1).sum()))).assign(product=p)
                  for p, g in data.items()]).reset_index()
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


def line_status(p, h, clock):
    if not len(h):
        return "가동 전", "오늘 아직 생산 기록 없음", None
    cur = h.iloc[-1]
    if (clock - cur["ts"]).total_seconds() > 1800:
        return "정지", f"마지막 샷 {cur['ts']:%H:%M}", cur
    w = h[h["warn"]].tail(1)
    if len(w) and w.index[0] >= h.index[-3]:
        return "경보", "검사 필요 — 그림의 ①②③ 부위부터 점검", w.iloc[0]
    if cur["since_restart"] < startup_n:
        return "주의", f"{cur['restart_kind']} 후 {int(cur['since_restart']) + 1}샷째 (검사 구간 {startup_n}샷)", cur
    return "정상", f"점수 {cur['score']:.2f} / 경보선 {THR[p]:.2f}" if pd.notna(cur["score"]) else "세션 초반 (기준 샷 모으는 중)", cur


@st.fragment(run_every=1.0 if st.session_state.playing else None)
def live():
    if st.session_state.playing:
        st.session_state.clock = min(st.session_state.clock + pd.Timedelta(seconds=speed), t1)
        if st.session_state.clock >= t1:
            st.session_state.playing = False
    clock = st.session_state.clock
    st.progress(float((clock - t0) / max(t1 - t0, pd.Timedelta(seconds=1))), text=f"현재 시각 {clock:%Y-%m-%d %H:%M:%S}")

    info = {p: (g[g["ts"] <= clock],) + line_status(p, g[g["ts"] <= clock], clock) for p, g in today.items()}
    cards = st.columns(len(info))
    for col, (p, (h, stt, sub, _)) in zip(cards, info.items()):
        pend = sum(1 for k in h.loc[h["insp"] != "", "ts"] if st.session_state.results.get(f"{p}|{k}", "대기") == "대기")
        col.markdown(f'<div class="card"><div class="dot" style="background:{LAMP[stt]}"></div><div><div class="ct">{LINES[p]} · {stt}</div>'
                     f'<div class="cs">{sub} · 오늘 {len(h):,}샷 · 경보 {int(h["warn"].sum())} · 검사 대기 {pend}</div></div></div>', unsafe_allow_html=True)
    live_lines = [p for p in today if len(info[p][0])]
    if not live_lines:
        st.info("아직 가동 중인 라인이 없습니다. ▶로 재생하세요.")
        return
    default = next((p for p in live_lines if info[p][1] == "경보"), live_lines[0])
    p = st.radio("설비", live_lines, index=live_lines.index(default), format_func=LINES.get, horizontal=True, label_visibility="collapsed")
    h, stt, sub, r = info[p]
    mid = st.container()
    with mid:
        if r is not None:
            when = f"{'경보 샷' if stt == '경보' else '현재 샷'} {r['ts']:%H:%M:%S} · 생산지시 {r['lot']} · 습도 z {float(r['rh']) if pd.notna(r['rh']) else 0:+.1f}"
            st.caption(when)
            components.html(machine_svg(r, stt), height=470)
    side, side2 = st.columns([3, 2])
    with side:
        st.markdown("**지금 확인할 것**")
        if r is not None:
            ranks = ae_ranks(r)
            rows = []
            for f in FEATS:
                lv, z = var_level(r, f)
                if lv or f in ranks:
                    part = next(PARTS[k][0] for k in PARTS if f in PARTS[k][1])
                    rows.append({"순위": "①②③"[ranks[f] - 1] if f in ranks else "", "부위": part, "항목": KO[f],
                                 "현재": fmt(r[f]), "평소": fmt(r.get("med_" + f)), "z": round(z, 1) if pd.notna(z) else None, "_o": (ranks.get(f, 9), -abs(z) if pd.notna(z) else 0)})
            if rows:
                R = pd.DataFrame(rows).sort_values("_o", key=lambda s: s.map(lambda t: t)).drop(columns="_o")
                st.dataframe(R, hide_index=True, use_container_width=True, height=min(38 * (len(R) + 1), 320))
            else:
                st.success("모든 부위가 평소 범위 안입니다.")
        ev = []
        for q, (hh, *_rest) in info.items():
            for _, rr in hh[hh["warn"]].iterrows():
                ev.append((rr["ts"], f"🔴 {LINES[q]} 경보"))
            for _, rr in hh[hh["order"]].iterrows():
                ev.append((rr["ts"], f"🟡 {LINES[q]} 생산지시 교체"))
            for _, rr in hh[hh["cold"]].iterrows():
                ev.append((rr["ts"], f"🟡 {LINES[q]} 냉간 기동"))
    with side2:
        st.markdown("**최근 이벤트**")
        if ev:
            for ts, txt in sorted(ev, reverse=True)[:8]:
                st.markdown(f"<div class='cs'>{ts:%H:%M:%S} · {txt}</div>", unsafe_allow_html=True)
        else:
            st.caption("아직 없음")
    if st.session_state.playing:
        st.caption("재생 중입니다. 검사 결과를 입력하려면 ⏸ 일시정지하세요.")


live()

# ---------------------------------------------------------------- 검사 대기열
clock = st.session_state.clock
with st.expander("검사 대기열 · 결과 입력", expanded=not st.session_state.playing):
    q = []
    for p, g in today.items():
        for _, r in g[(g["ts"] <= clock) & (g["insp"] != "")].iterrows():
            key = f"{p}|{r['ts']}"
            row = {"key": key, "시각": r["ts"], "라인": LINES[p], "사유": r["insp"], "우선": PRIORITY[r["insp"]],
                   "점검 부위(AE)": " · ".join(f"{'①②③'[j - 1]} {KO.get(r[f'cause_{j}'], '')}" for j in (1, 2, 3)) if r["insp"] == "모델 경보" and pd.notna(r.get("cause_1")) else "",
                   "검사 결과": st.session_state.results.get(key, "대기")}
            if show_label:
                row["실제 라벨"] = (r["reason"] if isinstance(r["reason"], str) else "불량") if r["y"] == 1 else ("양품" if r["y"] == 0 else "라벨 없음")
            q.append(row)
    if q:
        Q = pd.DataFrame(q)
        only_pending = st.toggle("대기 중인 것만", True)
        V = (Q[Q["검사 결과"] == "대기"] if only_pending else Q).sort_values(["우선", "시각"], ascending=[True, False]).head(60)
        c = st.columns(4)
        c[0].metric("검사 대상 (오늘 누적)", len(Q))
        c[1].metric("대기", int((Q["검사 결과"] == "대기").sum()))
        c[2].metric("검사 완료", int((Q["검사 결과"] != "대기").sum()))
        c[3].metric("발견 불량", int(Q["검사 결과"].isin(RESULTS[2:]).sum()))
        cfg = {"key": None, "시각": st.column_config.DatetimeColumn(format="HH:mm:ss"), "검사 결과": st.column_config.SelectboxColumn(options=RESULTS, required=True)}
        if st.session_state.playing:
            st.dataframe(V.drop(columns=["우선"]), hide_index=True, use_container_width=True, column_config=cfg)
        else:
            ed = st.data_editor(V.drop(columns=["우선"]), hide_index=True, use_container_width=True, key=f"ed_{day}",
                                disabled=[c_ for c_ in V.columns if c_ != "검사 결과"], column_config=cfg)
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
- **기계 그림의 색:** 각 공정값을 같은 세션 직전 30샷과 비교한 로버스트 z입니다(|z| ≥ {Z_WARN:.0f} 주의, ≥ {Z_BAD:.0f} 이상). 24개 공정값을 모두 부위에 연결했습니다.
  - 형체부: 형체 시간·형개 위치 / 금형: 금형 온도 3·4 / 실린더 1~6구역: 구역 온도 / 호퍼: 호퍼 온도
  - 스크루 구동·계량: 계량 시간·위치, 스크루 회전수, 배압, 쿠션 위치 / 사출 실린더: 사출 속도·압력, 절환 압력, 사출·충전 시간
- **경보:** 팀 최종 AE(배포 설정)의 같은 세션 기준 비율이 경보선(holdout 99.5% 분위)을 넘으면 경보입니다. AE가 꼽은 원인 후보 변수의 부위에 ①②③을 붙입니다. 그 샷과 다음 2샷을 검사합니다.
- **기동·교체 후 검사:** 2시간 이상 정지 후 재가동하거나 생산지시가 바뀌면 이후 {startup_n}샷을 검사합니다(교체 직후 50샷에 공정 급변의 42%).
- **습도 가중 표본:** 기본 {rand_pct:.1f}% × 1.30^습도z (다른 제품 694로트에서 습도 1SD당 불량 1.30배).
- **근거:** 이 검사 규칙은 시뮬레이터 시험장에서 같은 검사량 무작위보다 +13~19%p 더 찾았습니다(하한 +7.6%p, '분석·실험 보고서' 페이지).
- **주의:** 색과 ①②③은 점검 순서 제안입니다. 원인을 확정하지 않습니다. 가스 불량은 공정값에 흔적이 거의 없어 그림에 드러나지 않을 수 있습니다.
""")
