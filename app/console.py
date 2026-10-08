"""사출 공정 경보 콘솔 (현장 작업자 화면). 실행: streamlit run app/streamlit_app.py (첫 페이지)

디자인: ISA-101 고성능 HMI 원칙 — 회색 바탕, 정상 설비는 회색, 색은 이상 상태에만(빨강 = 경보·이상, 호박색 = 주의), 색과 모양을 함께 씀.
         값은 정상 범위 띠 위의 지침(아날로그 표시)으로. 핵심 지표 5개. 아이콘은 Lucide(MIT) 선 아이콘, 버튼은 Material 아이콘.
화면: 상단 상태줄(시각·라인·경보 수) → 왼쪽 경보 목록 / 가운데 사출성형기 측면도(부위·공정 단계 이상) / 오른쪽 이상 항목 지침
     → 검사 대기열 → 검사 결과 입력·기록 내보내기(CSV)
판정  부위 색   : 센서마다 같은 세션 직전 30샷 대비 로버스트 z (|z| ≥ 3 주의, ≥ 6 이상). 기준폭 = max(IQR/1.349, 기록 해상도 × 2)
      경보      : 팀 최종 AE 배포 설정(run_final.py 경보 모델, 같은 세션 기준 비율 > holdout 99.5%). 경보 시 AE 원인 후보 부위에 순위 표시
      검사 규칙 : 시험장에서 검증한 최종 검사 정책(twin/policy.py P3와 같음) — 경보 샷 + 냉간 기동·생산지시 교체 후 N샷 + 습도 가중 표본(기본 1% × 1.30^습도z),
                  어떤 사유로 검사한 샷이든 불량이 확인되면 직전 10샷 소급 + 이후 10샷 추가 검사.
                  불량 확인 = 작업자가 입력한 검사 결과(가스·미성형·기타 불량). 입력이 없는 샷은 재생 데이터의 실제 라벨(y = 1)을 결과로 본다
데이터: CN7·RG3 실측 공정 흐름 재생 (운영은 실측 기준). 점수·원인 후보는 app/export_data.py가 미리 계산.
실린더 구역 번호: 1구역이 노즐 쪽(기록 온도가 1구역 285°C → 6구역 235°C로 낮아짐).
"""
import html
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
UNIT = {"Injection_Time": "s", "Filling_Time": "s", "Plasticizing_Time": "s", "Cycle_Time": "s", "Clamp_Close_Time": "s", "Cushion_Position": "mm",
        "Plasticizing_Position": "mm", "Clamp_Open_Position": "mm", "Max_Injection_Speed": "mm/s", "Max_Screw_RPM": "rpm", "Average_Screw_RPM": "rpm",
        "Max_Injection_Pressure": "MPa", "Max_Switch_Over_Pressure": "MPa", "Max_Back_Pressure": "MPa", "Average_Back_Pressure": "MPa",
        "Hopper_Temperature": "°C", "Mold_Temperature_3": "°C", "Mold_Temperature_4": "°C", **{f"Barrel_Temperature_{i}": "°C" for i in range(1, 7)}}
PARTS = {
    "clamp": ("형체부", ["Clamp_Close_Time", "Clamp_Open_Position"]),
    "mold": ("금형", ["Mold_Temperature_3", "Mold_Temperature_4"]),
    **{f"b{i}": (f"실린더 {i}구역", [f"Barrel_Temperature_{i}"]) for i in range(1, 7)},
    "hopper": ("호퍼", ["Hopper_Temperature"]),
    "screw": ("스크루·계량", ["Plasticizing_Time", "Plasticizing_Position", "Max_Screw_RPM", "Average_Screw_RPM", "Max_Back_Pressure",
                               "Average_Back_Pressure", "Cushion_Position"]),
    "inject": ("사출 실린더", ["Max_Injection_Speed", "Max_Injection_Pressure", "Max_Switch_Over_Pressure", "Injection_Time", "Filling_Time"]),
    "cycle": ("사이클", ["Cycle_Time"]),
}
STAGES = [
    ("형체", ["Clamp_Close_Time"]),
    ("사출·충전", ["Injection_Time", "Filling_Time", "Max_Injection_Speed", "Max_Injection_Pressure"]),
    ("절환·보압", ["Max_Switch_Over_Pressure", "Cushion_Position"]),
    ("계량·가소화", ["Plasticizing_Time", "Plasticizing_Position", "Max_Screw_RPM", "Average_Screw_RPM", "Max_Back_Pressure",
                 "Average_Back_Pressure", "Hopper_Temperature"] + [f"Barrel_Temperature_{i}" for i in range(1, 7)]),
    ("냉각", ["Mold_Temperature_3", "Mold_Temperature_4"]),
    ("형개·취출", ["Clamp_Open_Position"]),
]
LINES = {"CN7": "CN7 라인", "RG3": "RG3 라인"}
RH_RR = 1.30
RESULTS = ["대기", "양품", "가스", "미성형", "기타 불량"]
PRIORITY = {"모델 경보": 1, "불량 확인 후 추가": 2, "기동·교체 후": 3, "습도 가중 표본": 4}
RETRO_N = 10                                                         # 불량 확인 시 앞뒤 추가 검사 샷 수 (twin/policy.py retro_n)
Z_WARN, Z_BAD = 3.0, 6.0

# ISA-101 팔레트: 정상 = 회색 계열, 이상만 색
C = {"bg": "#EEF2F6", "panel": "#FFFFFF", "panel2": "#F5F7FA", "line": "#D0D7E0", "ink": "#16202B", "ink2": "#4A5665", "ink3": "#7B8694",
     "eq": "#DCE3EB", "eq_s": "#5F6B7A", "warn": "#E3A21A", "warn_bg": "#F4DFA8", "bad": "#C8261B", "bad_bg": "#F2C1BC", "sel": "#2C5D8F"}
FILL = {0: C["eq"], 1: C["warn_bg"], 2: C["bad_bg"]}
STROKE = {0: C["eq_s"], 1: C["warn"], 2: C["bad"]}
LEVEL_KO = {0: "정상", 1: "주의", 2: "이상"}
FONTS = ('<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>'
         '<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@500;600&family=IBM+Plex+Sans+KR:wght@400;500;600;700&display=swap" rel="stylesheet">')

# Lucide 아이콘 (MIT, lucide.dev) — 선 아이콘 경로
ICON = {
    "alarm": '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3"/><path d="M12 9v4"/><path d="M12 17h.01"/>',
    "caution": '<path d="M2.7 10.3a2.41 2.41 0 0 0 0 3.41l7.59 7.59a2.41 2.41 0 0 0 3.41 0l7.59-7.59a2.41 2.41 0 0 0 0-3.41L13.7 2.71a2.41 2.41 0 0 0-3.41 0z"/><path d="M12 8v4"/><path d="M12 16h.01"/>',
    "ok": '<circle cx="12" cy="12" r="10"/><path d="m9 12 2 2 4-4"/>',
    "stop": '<path d="M12 2v10"/><path d="M18.4 6.6a9 9 0 1 1-12.77.04"/>',
    "restart": '<path d="M21 12a9 9 0 1 1-9-9c2.52 0 4.93 1 6.74 2.74L21 8"/><path d="M21 3v5h-5"/>',
    "lot": '<path d="M11 21.73a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16V8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73z"/><path d="M12 22V12"/><path d="m3.3 7 8.7 5 8.7-5"/>',
    "humidity": '<path d="M12 22a7 7 0 0 0 7-7c0-2-1-3.9-3-5.5s-3.5-4-4-6.5c-.5 2.5-2 4.9-4 6.5C6 11.1 5 13 5 15a7 7 0 0 0 7 7z"/>',
    "clock": '<circle cx="12" cy="12" r="10"/><path d="M12 6v6l4 2"/>',
    "inspect": '<circle cx="11" cy="11" r="8"/><path d="m21 21-4.3-4.3"/>',
    "activity": '<path d="M22 12h-4l-3 9L9 3l-3 9H2"/>',
}


def icon(name, color, size=18, sw=2):
    return (f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="{sw}" '
            f'stroke-linecap="round" stroke-linejoin="round" style="flex:none;vertical-align:-3px">{ICON[name]}</svg>')


st.markdown(FONTS + f"""<style>
.stApp *:not([data-testid*="Icon"]):not([class*="material-symbols"]) {{ font-family: 'IBM Plex Sans KR', sans-serif; }}
[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stToolbar"], [data-testid="stDecoration"] {{ display: none; }}
.block-container {{ padding-top: 1.2rem; padding-bottom: 2rem; max-width: 1440px; }}
[data-testid="stSidebar"] {{ background: {C['panel']}; border-right: 1px solid {C['line']}; }}
div[data-testid="stExpander"] details {{ background: {C['panel']}; border: 1px solid {C['line']}; border-radius: 6px; }}
.stButton > button {{ border-radius: 6px; border: 1px solid {C['line']}; background: {C['panel2']}; }}
.stButton > button:hover {{ border-color: {C['sel']}; color: {C['sel']}; }}
h1, h2, h3 {{ letter-spacing: -0.01em; }}
</style>""", unsafe_allow_html=True)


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
            g[f"z_{f}"], g[f"med_{f}"], g[f"s_{f}"] = z[f], med[f], scale[f]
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


def insp_reason(g, startup_n, rand_rate, retro_n=RETRO_N, bad=None):
    """(검사 사유, 검사 요청 시각). 시뮬레이터 정책(twin/policy.py)과 같은 순서로 샷을 따라가며 정한다.
    검사한 샷이 불량이면(재생에서는 실제 라벨) 같은 날 직전 retro_n샷을 소급 검사하고 이후 retro_n샷도 검사한다.
    소급 검사의 요청 시각은 불량이 확인된 샷의 시각 → 그 전에는 대기열에 나타나지 않는다."""
    w = g["warn"].to_numpy()
    start = g["since_restart"].to_numpy() < startup_n
    samp = g["u"].to_numpy() < rand_rate * RH_RR ** g["rh"].fillna(0).to_numpy()
    reason = np.select([w, start, samp], ["모델 경보", "기동·교체 후", "습도 가중 표본"], "").astype(object)
    ts = g["ts"].to_numpy(); at = ts.copy()
    if bad is None:
        bad = (g["y"] == 1).to_numpy() if "y" in g else np.zeros(len(g), bool)
    date = g["date"].to_numpy()
    fwd_until, fwd_date = -1, None
    for t in range(len(g)):
        if reason[t] == "" and t <= fwd_until and date[t] == fwd_date:
            reason[t] = "불량 확인 후 추가"
        if reason[t] != "" and bad[t]:
            for i in range(max(0, t - retro_n), t):
                if reason[i] == "" and date[i] == date[t]:
                    reason[i], at[i] = "불량 확인 후 추가", ts[t]
            fwd_until, fwd_date = t + retro_n, date[t]
    return reason, at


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


def esc(x):
    return html.escape(str(x))


def part_state(r, ranks):
    state = {}
    for k, (name, vs) in PARTS.items():
        lv, tips, rk = 0, [], []
        for f in vs:
            l_, z = var_level(r, f)
            if f in ranks:
                l_ = max(l_, 1)
                rk.append(ranks[f])
            lv = max(lv, l_)
            tips.append(f"{KO[f]} {fmt(r[f])} {UNIT[f]} (평소 {fmt(r.get('med_' + f))}, z {z:+.1f})" if pd.notna(z) else f"{KO[f]} {fmt(r[f])} {UNIT[f]}")
        state[k] = (lv, f"{name}: {LEVEL_KO[lv]}\n" + "\n".join(tips), sorted(rk))
    return state


def machine_svg(r):
    ranks = ae_ranks(r)
    S = part_state(r, ranks)
    T = 'font-family="IBM Plex Sans KR, sans-serif"'

    def part(k, shape):
        lv, tip, _ = S[k]
        return f'<g><title>{esc(tip)}</title>{shape.format(f=FILL[lv], s=STROKE[lv], w=2.5 if lv else 1.5)}</g>'

    def tag(k, x, y):
        rk = S[k][2]
        if not rk:
            return ""
        txt = "·".join(str(i) for i in rk)
        w = 30 + 14 * (len(rk) - 1)
        return (f'<g><rect x="{x - w / 2}" y="{y - 12}" width="{w}" height="24" rx="3" fill="{C["ink"]}"/>'
                f'<text x="{x}" y="{y + 5}" text-anchor="middle" font-size="13" font-weight="600" fill="#fff" {T}>AE {txt}</text></g>')

    def label(k, x, y, anchor="middle"):
        lv = S[k][0]
        name = PARTS[k][0]
        mark = ""
        if lv:
            dx = {"middle": -len(name) * 7.6 - 12, "start": -16}[anchor]
            shape = (f'<path d="M{x + dx} {y - 12} l7 12 h-14 z" fill="{C["bad"]}"/>' if lv == 2 else
                     f'<path d="M{x + dx} {y - 13} l6.5 6.5 l-6.5 6.5 l-6.5 -6.5 z" fill="{C["warn"]}"/>')
            mark = shape
        color = STROKE[lv] if lv else C["ink2"]
        return mark + f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="15" font-weight="{600 if lv else 500}" fill="{color}" {T}>{name}</text>'

    chips = []
    w_, x0 = 148, 24
    for i, (sname, vs) in enumerate(STAGES):
        lv = max((max(var_level(r, f)[0], 1) if f in ranks else var_level(r, f)[0]) for f in vs)
        x = x0 + i * (w_ + 12)
        fill = {0: C["panel2"], 1: C["warn_bg"], 2: C["bad_bg"]}[lv]
        chips.append(f'<g><title>{esc(sname + ": " + ", ".join(KO[f] for f in vs))}</title>'
                     f'<rect x="{x}" y="12" width="{w_}" height="32" rx="4" fill="{fill}" stroke="{STROKE[lv] if lv else C["line"]}" stroke-width="{2.5 if lv else 1}"/>'
                     f'<text x="{x + w_ / 2}" y="33" text-anchor="middle" font-size="14.5" font-weight="{600 if lv else 500}" fill="{STROKE[lv] if lv else C["ink2"]}" {T}>{i + 1}. {sname}</text></g>')
    barrel = "".join(part(f"b{i}", f'<rect x="{352 + (i - 1) * 66}" y="196" width="64" height="44" fill="{{f}}" stroke="{{s}}" stroke-width="{{w}}"/>')
                     + f'<text x="{384 + (i - 1) * 66}" y="223" text-anchor="middle" font-size="14" font-weight="600" fill="{C["ink2"]}" {T}>{i}</text>' for i in range(1, 7))
    btags = "".join(tag(f"b{i}", 384 + (i - 1) * 66, 182) for i in range(1, 7))
    blv = max(S[f"b{i}"][0] for i in range(1, 7))
    cyc = S["cycle"][0]
    return f'''<svg viewBox="0 0 1000 356" xmlns="http://www.w3.org/2000/svg" style="width:100%;height:auto;display:block">
{"".join(chips)}
<rect x="20" y="318" width="960" height="30" rx="2" fill="#E3E8EE" stroke="{C["line"]}"/>
<rect x="64" y="290" width="26" height="28" fill="#C9D1DB"/><rect x="902" y="290" width="26" height="28" fill="#C9D1DB"/>
{part("clamp", '<rect x="30" y="168" width="92" height="94" rx="4" fill="{f}" stroke="{s}" stroke-width="{w}"/><rect x="150" y="134" width="24" height="160" fill="{f}" stroke="{s}" stroke-width="{w}"/>')}
<line x1="122" y1="158" x2="310" y2="158" stroke="#98A3B0" stroke-width="5"/><line x1="122" y1="270" x2="310" y2="270" stroke="#98A3B0" stroke-width="5"/>
<rect x="122" y="205" width="28" height="18" fill="#B4BECA"/>
{label("clamp", 76, 288)}{tag("clamp", 76, 152)}
{part("mold", '<rect x="180" y="166" width="48" height="96" fill="{f}" stroke="{s}" stroke-width="{w}"/><rect x="230" y="166" width="48" height="96" fill="{f}" stroke="{s}" stroke-width="{w}"/>')}
<path d="M216 198 h28 v32 h-28 z" fill="none" stroke="{C["ink3"]}" stroke-dasharray="3 2"/>
{label("mold", 229, 122)}{tag("mold", 229, 96)}
<rect x="284" y="134" width="24" height="160" fill="#C9D1DB" stroke="{C["eq_s"]}" stroke-width="1.5"/>
<path d="M308 210 L352 202 L352 234 L308 226 z" fill="#C9D1DB" stroke="{C["eq_s"]}" stroke-width="1.5"/>
{barrel}{btags}
<line x1="356" y1="218" x2="744" y2="218" stroke="{C["ink3"]}" stroke-width="1.5" stroke-dasharray="9 6"/>
<text x="550" y="266" text-anchor="middle" font-size="15" font-weight="{600 if blv else 500}" fill="{STROKE[blv] if blv else C["ink2"]}" {T}>가열 실린더 1–6구역 (1 = 노즐 쪽)</text>
{part("hopper", '<path d="M690 88 L770 88 L748 158 L712 158 z" fill="{f}" stroke="{s}" stroke-width="{w}"/><rect x="718" y="158" width="24" height="38" fill="{f}" stroke="{s}" stroke-width="{w}"/>')}
{label("hopper", 790, 112, "start")}{tag("hopper", 730, 74)}
{part("screw", '<rect x="752" y="172" width="112" height="90" rx="4" fill="{f}" stroke="{s}" stroke-width="{w}"/>')}
<circle cx="808" cy="217" r="21" fill="none" stroke="{C["ink3"]}" stroke-width="1.5"/><path d="M808 196 v42 M787 217 h42" stroke="{C["ink3"]}" stroke-width="1.5"/>
{label("screw", 808, 288)}{tag("screw", 808, 158)}
{part("inject", '<rect x="868" y="182" width="100" height="70" rx="4" fill="{f}" stroke="{s}" stroke-width="{w}"/>')}
<rect x="868" y="209" width="30" height="16" fill="#B4BECA"/>
{label("inject", 918, 288)}{tag("inject", 918, 168)}
<g><title>{esc(S["cycle"][1])}</title><rect x="852" y="84" width="128" height="50" rx="4" fill="{FILL[cyc] if cyc else C["panel2"]}" stroke="{STROKE[cyc] if cyc else C["line"]}" stroke-width="{2.5 if cyc else 1}"/>
<text x="916" y="104" text-anchor="middle" font-size="12.5" fill="{C["ink2"]}" {T}>사이클 시간</text>
<text x="916" y="125" text-anchor="middle" font-size="17" font-weight="600" fill="{C["ink"]}" font-family="IBM Plex Mono, monospace">{fmt(r["Cycle_Time"])} s</text></g>{tag("cycle", 916, 72)}
</svg>'''


def gauge_rows(r, ranks):
    rows = []
    for f in FEATS:
        lv, z = var_level(r, f)
        if lv or f in ranks:
            rows.append((ranks.get(f, 9), -abs(z) if pd.notna(z) else 0, f, lv, z))
    rows.sort()
    out = []
    for rk, _, f, lv, z in rows[:6]:
        med, sc, v = r.get("med_" + f), r.get("s_" + f), r[f]
        if pd.isna(z) or pd.isna(sc) or sc <= 0:
            continue
        lo, hi = med - 8 * sc, med + 8 * sc
        pos = lambda x: 100 * (min(max(x, lo), hi) - lo) / (hi - lo)
        col = STROKE[lv] if lv else C["ink2"]
        rank = f'<span class="rk">AE {rk}</span>' if rk < 9 else ""
        out.append(f'''<div class="g"><div class="gh"><span class="gn">{rank}{KO[f]}</span><span class="gv" style="color:{col}">{fmt(v)}<small> {UNIT[f]}</small></span></div>
<div class="gb"><div class="gw" style="left:{pos(med - 6 * sc)}%;width:{pos(med + 6 * sc) - pos(med - 6 * sc)}%"></div>
<div class="gn3" style="left:{pos(med - 3 * sc)}%;width:{pos(med + 3 * sc) - pos(med - 3 * sc)}%"></div>
<div class="gm" style="left:{pos(med)}%"></div><div class="gp" style="left:{pos(v)}%;border-top-color:{col}"></div></div>
<div class="gf"><span>평소 {fmt(med)}</span><span>z {z:+.1f}</span></div></div>''')
    return "".join(out) or f'<div class="empty">{icon("ok", C["ink3"], 20)}<span>모든 항목이 평소 범위 안입니다.</span></div>'


def trend_svg(h, thr):
    s = h["score"].tail(150).to_numpy()
    if not len(s):
        return ""
    cap = 3 * thr
    y = lambda v: 70 - 64 * min(v, cap) / cap
    pts = " ".join(f"{6 + 988 * i / max(len(s) - 1, 1):.1f},{y(v):.1f}" for i, v in enumerate(s) if np.isfinite(v))
    warn = h["warn"].tail(150).to_numpy()
    dots = "".join(f'<path d="M{6 + 988 * i / max(len(s) - 1, 1) - 5:.1f} {y(min(s[i], cap)) + 4:.1f} l5 -9 l5 9 z" fill="{C["bad"]}"/>'
                   for i in np.where(warn)[0] if np.isfinite(s[i]))
    return f'''<svg viewBox="0 0 1000 76" preserveAspectRatio="none" style="width:100%;height:76px;display:block">
<rect x="0" y="{y(thr):.1f}" width="1000" height="{70 - y(thr):.1f}" fill="{C["panel2"]}"/>
<line x1="0" x2="1000" y1="{y(thr):.1f}" y2="{y(thr):.1f}" stroke="{C["bad"]}" stroke-dasharray="6 4" stroke-width="1.2"/>
<polyline points="{pts}" fill="none" stroke="{C["ink"]}" stroke-width="1.6" vector-effect="non-scaling-stroke"/>{dots}</svg>'''


def legend_html():
    """그림 아래 작은 범례 칸. 정확한 정의는 마우스를 올리면 (title)."""
    sw = lambda fill, stroke, w=1.5: f'<svg width="26" height="16"><rect x="1" y="1" width="24" height="14" rx="2" fill="{fill}" stroke="{stroke}" stroke-width="{w}"/></svg>'
    items = [
        (sw(C["eq"], C["eq_s"]), "정상", "평소 범위 안 (같은 세션 직전 30샷 대비 |z| < 3)"),
        (sw(C["warn_bg"], C["warn"], 2) + '<svg width="14" height="14"><path d="M7 1 l6 6 l-6 6 l-6 -6 z" fill="' + C["warn"] + '"/></svg>', "주의",
         "평소보다 벗어남 (|z| ≥ 3)"),
        (sw(C["bad_bg"], C["bad"], 2) + '<svg width="14" height="14"><path d="M7 1 l6.5 12 h-13 z" fill="' + C["bad"] + '"/></svg>', "이상",
         "크게 벗어남 (|z| ≥ 6)"),
        (f'<span style="background:{C["ink"]};color:#fff;font-size:11px;font-weight:600;padding:1px 6px;border-radius:3px">AE 1</span>', "점검 순서",
         "최종 AE 경보가 꼽은 원인 후보 순위 (원인 확정 아님)"),
        (f'<svg width="34" height="16"><path d="M1 12 l6 -3 l5 2 l6 -7 l5 4 l10 -3" fill="none" stroke="{C["ink"]}" stroke-width="1.5"/>'
         f'<line x1="0" x2="34" y1="6" y2="6" stroke="{C["bad"]}" stroke-dasharray="4 3"/></svg>', "경보 점수 · 경보선", "점선을 넘으면 경보 (holdout 99.5% 분위)"),
        (f'<svg width="44" height="18"><rect x="1" y="6" width="42" height="9" fill="{C["panel2"]}" stroke="#D3DAE3"/><rect x="12" y="6" width="20" height="9" fill="#C3CCD7"/>'
         f'<line x1="22" x2="22" y1="3" y2="18" stroke="{C["ink3"]}" stroke-width="1.5"/><path d="M33 0 l4 6 h-8 z" fill="{C["bad"]}" transform="rotate(180 33 3)"/></svg>',
         "평소 범위 · 현재값", "짙은 띠 = 평소 범위, 세로선 = 평소값, 삼각형 = 현재값"),
    ]
    return '<div class="lg"><span class="lt">보는 법</span>' + "".join(
        f'<span class="li" title="{esc(tip)}">{g}<span>{esc(t)}</span></span>' for g, t, tip in items) + "</div>"


def board_html(p, h, stt, sub, r, events, kpi, thr, queue):
    head_icon = {"경보": icon("alarm", C["bad"], 26, 2.2), "주의": icon("caution", C["warn"], 26, 2.2), "정상": icon("ok", C["ink3"], 26),
                 "정지": icon("stop", C["ink3"], 26), "가동 전": icon("stop", C["ink3"], 26)}[stt]
    head_bg = {"경보": C["bad_bg"], "주의": C["warn_bg"]}.get(stt, C["panel"])
    head_bd = {"경보": C["bad"], "주의": C["warn"]}.get(stt, C["line"])
    ev_html = "".join(f'<li>{icon(i_, c_, 16)}<span class="t">{ts:%H:%M:%S}</span><span>{esc(txt)}</span></li>' for ts, txt, i_, c_ in events) \
        or f'<li class="empty">아직 기록이 없습니다.</li>'
    k_html = "".join(f'<div class="k"><div class="kl">{esc(l_)}</div><div class="kv">{v}</div><div class="ks">{esc(s_)}</div></div>' for l_, v, s_ in kpi)
    meta = ""
    if r is not None:
        rh = float(r["rh"]) if pd.notna(r["rh"]) else 0.0
        meta = (f'<span>{icon("clock", C["ink2"], 15)} {"경보 샷" if stt == "경보" else "현재 샷"} {r["ts"]:%H:%M:%S}</span>'
                f'<span>{icon("lot", C["ink2"], 15)} 생산지시 {esc(r["lot"])}</span>'
                f'<span>{icon("humidity", C["ink2"], 15)} 습도 z {rh:+.1f} · 표본 ×{RH_RR ** rh:.2f}</span>')
    body = machine_svg(r) if r is not None else '<div class="empty big">이 라인은 지금 가동하지 않습니다.</div>'
    reason_icon = {"모델 경보": ("alarm", C["bad"]), "불량 확인 후 추가": ("inspect", C["bad"]), "기동·교체 후": ("restart", C["warn"]), "습도 가중 표본": ("humidity", C["ink3"])}
    q_html = "".join(f'<li>{icon(*reason_icon[rs], 16)}<span class="t">{ts:%H:%M:%S}</span><span>{esc(rs)}{(" · " + esc(c_)) if c_ else ""}</span></li>'
                     for ts, rs, c_ in queue) or '<li class="empty">대기 중인 검사가 없습니다.</li>'
    ranks = ae_ranks(r) if r is not None else {}
    return FONTS + f'''<style>
*{{box-sizing:border-box}} body{{margin:0;font-family:'IBM Plex Sans KR',sans-serif;color:{C["ink"]};background:transparent}}
.mono,.kv,.gv,.t{{font-family:'IBM Plex Mono',monospace}}
.head{{display:flex;align-items:center;gap:14px;padding:12px 16px;border:1.5px solid {head_bd};background:{head_bg};border-radius:6px}}
.hl{{font-size:19px;font-weight:700}} .hs{{font-size:13.5px;color:{C["ink2"]};margin-top:2px}}
.meta{{margin-left:auto;display:flex;gap:18px;font-size:13px;color:{C["ink2"]};flex-wrap:wrap;justify-content:flex-end}}
.kpis{{display:grid;grid-template-columns:repeat(5,1fr);gap:8px;margin:10px 0}}
.k{{background:{C["panel"]};border:1px solid {C["line"]};border-radius:6px;padding:9px 12px}}
.kl{{font-size:12.5px;color:{C["ink2"]}}} .kv{{font-size:24px;font-weight:600;margin-top:2px}} .ks{{font-size:12px;color:{C["ink3"]}}}
.grid{{display:grid;grid-template-columns:1.15fr 1fr 1fr;gap:10px;margin-top:10px}}
.pn{{background:{C["panel"]};border:1px solid {C["line"]};border-radius:6px;padding:12px}}
.pt{{font-size:13.5px;font-weight:600;color:{C["ink2"]};margin:0 0 8px;display:flex;align-items:center;gap:6px}}
ul{{list-style:none;margin:0;padding:0}} li{{display:flex;gap:8px;align-items:flex-start;font-size:13px;padding:6px 0;border-bottom:1px solid #E6EAF0}}
li .t{{color:{C["ink2"]};font-size:12.5px;flex:none}}
.g{{padding:8px 0 10px;border-bottom:1px solid #E6EAF0}} .gh{{display:flex;justify-content:space-between;align-items:baseline;font-size:13.5px}}
.gv{{font-size:16px;font-weight:600}} .gv small{{font-size:11px;color:{C["ink3"]};font-weight:500}}
.rk{{background:{C["ink"]};color:#fff;font-size:11px;padding:1px 5px;border-radius:3px;margin-right:6px}}
.gb{{position:relative;height:14px;margin-top:7px;background:{C["panel2"]};border:1px solid #D3DAE3;border-radius:2px}}
.gw{{position:absolute;top:0;bottom:0;background:#E7ECF2}} .gn3{{position:absolute;top:0;bottom:0;background:#C3CCD7}}
.gm{{position:absolute;top:-3px;bottom:-3px;width:1.5px;background:{C["ink3"]}}}
.gp{{position:absolute;top:-9px;width:0;height:0;margin-left:-7px;border-left:7px solid transparent;border-right:7px solid transparent;border-top:10px solid}}
.gf{{display:flex;justify-content:space-between;font-size:11.5px;color:{C["ink3"]};margin-top:4px}}
.empty{{display:flex;gap:8px;align-items:center;color:{C["ink3"]};font-size:13px;padding:8px 0}} .big{{padding:80px 0;justify-content:center}}
.tr{{margin-top:8px}}
.lg{{display:flex;flex-wrap:wrap;gap:6px 22px;align-items:center;margin-top:10px;padding:9px 14px;background:{C["panel"]};border:1px solid {C["line"]};border-radius:6px;font-size:12.5px;color:{C["ink2"]}}}
.lg .li{{display:flex;align-items:center;gap:7px;cursor:help}} .lg .lt{{font-weight:600;color:{C["ink2"]};margin-right:2px}} .trl{{display:flex;justify-content:space-between;font-size:12px;color:{C["ink3"]};margin-bottom:2px}}
</style>
<div class="head">{head_icon}<div><div class="hl">{LINES[p]} · {stt}</div><div class="hs">{esc(sub)}</div></div><div class="meta">{meta}</div></div>
<div class="kpis">{k_html}</div>
<div class="pn">{body}
  <div class="tr"><div class="trl"><span>경보 점수 추이 · 최근 150샷</span><span class="mono">경보선 {thr:.2f}</span></div>{trend_svg(h, thr)}</div></div>
{legend_html()}
<div class="grid">
 <div class="pn"><div class="pt">{icon("caution", C["ink2"], 15)}지금 확인할 항목</div><div class="gg">{gauge_rows(r, ranks) if r is not None else ""}</div>
</div>
 <div class="pn"><div class="pt">{icon("inspect", C["ink2"], 15)}검사 대기 (우선순위순)</div><ul>{q_html}</ul></div>
 <div class="pn"><div class="pt">{icon("activity", C["ink2"], 15)}경보·이벤트 기록</div><ul>{ev_html}</ul></div>
</div>'''


data, THR = load()
STARTUP_N, RAND_RATE = 30, 0.01                                      # 최종 검사 정책 기본값 (시험장에서 검증한 P3)
SPEED, TICK = 60, 1.0                                                # 1초에 실측 60초 진행
SKIP_GAP = 600                                                       # 두 라인 모두 10분 넘게 샷이 없으면 다음 샷 직전으로 건너뜀
START = pd.Timestamp("2020-10-16 03:45:00")                          # 처음 화면을 연 시점의 재생 위치 (경보가 있는 구간)
DEFECT_RESULTS = {"가스", "미성형", "기타 불량"}
st.session_state.setdefault("results", {})                         # "제품|샷 시각" → {라인, 샷 시각, 검사 사유, 결과, 입력 시각}


def shot_key(p, ts):
    return f"{p}|{pd.Timestamp(ts).isoformat()}"


for p in data:
    g = data[p]
    bad = (g["y"] == 1).to_numpy() if "y" in g else np.zeros(len(g), bool)
    entered = {k: v["결과"] for k, v in st.session_state.results.items() if k.startswith(p + "|")}
    if entered:                                                      # 입력한 검사 결과가 라벨보다 우선
        keys = [shot_key(p, t) for t in g["ts"]]
        bad = np.array([(entered[k] in DEFECT_RESULTS) if k in entered else b for k, b in zip(keys, bad)])
    data[p]["insp"], data[p]["insp_at"] = insp_reason(g, STARTUP_N, RAND_RATE, bad=bad)
ALL_TS = np.sort(np.concatenate([g["ts"].to_numpy() for g in data.values()]))
st.session_state.setdefault("clock", START)

st.markdown(f"""<style>
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], [data-testid="stSidebarNav"] {{ display: none !important; }}
</style>""", unsafe_allow_html=True)


def advance(clock):
    clock = clock + pd.Timedelta(seconds=SPEED * TICK)
    i = np.searchsorted(ALL_TS, np.datetime64(clock))
    if i >= len(ALL_TS):
        return START                                                 # 데이터 끝 → 처음으로
    nxt = pd.Timestamp(ALL_TS[i])
    if (nxt - clock).total_seconds() > SKIP_GAP:
        clock = nxt - pd.Timedelta(seconds=30)
    return clock


def line_status(p, h, clock):
    if not len(h):
        return "정지", "오늘 아직 생산 기록 없음", None
    cur = h.iloc[-1]
    if (clock - cur["ts"]).total_seconds() > 1800:
        return "정지", f"마지막 샷 {cur['ts']:%H:%M} 이후 생산 기록 없음", cur
    w = h[h["warn"]].tail(1)
    if len(w) and w.index[0] >= h.index[-3]:
        return "경보", "경보 샷 검사 · 불량이면 앞뒤 10샷 추가 · 그림에 표시된 부위부터 점검", w.iloc[0]
    if cur["since_restart"] < STARTUP_N:
        return "주의", f"{cur['restart_kind']} 후 {int(cur['since_restart']) + 1}샷째 — 검사 구간 {STARTUP_N}샷", cur
    return "정상", (f"경보 점수 {cur['score']:.2f} / 경보선 {THR[p]:.2f}" if pd.notna(cur["score"]) else "세션 초반 — 기준 샷을 모으는 중"), cur


def header(line_key, info, right_html):
    """제목 · 라인 선택 · 오른쪽 정보. 선택된 라인 코드 반환."""
    opts = list(info)
    auto = next((p for p in opts if info[p][1] == "경보"), next((p for p in opts if info[p][1] != "정지"), opts[0]))
    c0, c1, c2 = st.columns([3.2, 2, 2.2], vertical_alignment="center")
    c0.markdown(f"<div style='display:flex;align-items:center;gap:10px'>{icon('activity', C['ink'], 26, 2.2)}"
                f"<div><div style='font-size:22px;font-weight:700'>사출 공정 경보 콘솔</div>"
                f"<div style='font-size:13px;color:{C['ink2']}'>CN7 · RG3 라인 · 최종 AE 경보 · 운영 규칙 검사</div></div></div>", unsafe_allow_html=True)
    pick = c1.segmented_control("라인", ["자동"] + opts, default="자동", format_func=lambda q: "경보 라인 자동" if q == "자동" else LINES[q],
                                key=line_key, label_visibility="collapsed")
    p = auto if pick in (None, "자동") else pick
    others = " · ".join(f"{LINES[q]} {info[q][1]}" for q in opts if q != p)
    c2.markdown(f"<div style='text-align:right;line-height:1.35'>{right_html}<br><span style='font-size:12.5px;color:{C['ink3']}'>{others}</span></div>",
                unsafe_allow_html=True)
    return p


def render(clock, line_key, right_html, show_label=False, height=1230):
    """clock 시점의 보드. 그날 0시 ~ clock 사이 기록으로 지표·대기열·이벤트를 만든다."""
    day = clock.normalize()
    today = {p: g[(g["ts"] >= day) & (g["ts"] <= clock)] for p, g in data.items()}
    info = {p: (h,) + line_status(p, h, clock) for p, h in today.items()}
    p = header(line_key, info, right_html)
    h, stt, sub, r = info[p]
    pend = h[(h["insp"] != "") & (h["insp_at"] <= clock)]
    ct = h["Cycle_Time"].tail(1)
    kpi = [("오늘 생산", f"{len(h):,}", "샷"),
           ("경보", f"{int(h['warn'].sum())}", f"경보선 {THR[p]:.2f}"),
           ("검사 대상", f"{len(pend)}", "운영 규칙 기준"),
           ("검사율", f"{100 * len(pend) / len(h):.1f}%" if len(h) else "—", "오늘 누적"),
           ("사이클 시간", f"{fmt(ct.iloc[0])} s" if len(ct) else "—", f"평소 {fmt(r.get('med_Cycle_Time'))} s" if r is not None else "")]
    queue = []
    for _, rr in pend.sort_values("ts", ascending=False).head(40).iterrows():
        c_ = ", ".join(KO.get(rr.get(f"cause_{j}"), "") for j in (1, 2) if pd.notna(rr.get(f"cause_{j}"))) if rr["insp"] == "모델 경보" else ""
        if show_label and rr["y"] == 1:
            c_ = (c_ + " · " if c_ else "") + "실제 불량: " + (rr["reason"] if isinstance(rr["reason"], str) else "불량")
        queue.append((PRIORITY[rr["insp"]], -rr["ts"].value, rr["ts"], rr["insp"], c_))
    queue = [(ts, rs, c_) for _, _, ts, rs, c_ in sorted(queue)[:9]]
    events = []
    for _, rr in h[h["warn"]].iterrows():
        events.append((rr["ts"], "경보 — AE 원인 후보: " + ", ".join(KO.get(rr.get(f"cause_{j}"), "") for j in (1, 2) if pd.notna(rr.get(f"cause_{j}"))),
                       "alarm", C["bad"]))
    for _, rr in h[h["order"]].iterrows():
        events.append((rr["ts"], f"생산지시 교체 → {STARTUP_N}샷 검사", "lot", C["warn"]))
    for _, rr in h[h["cold"]].iterrows():
        events.append((rr["ts"], f"냉간 기동 → {STARTUP_N}샷 검사", "restart", C["warn"]))
    for _, rr in h[h["stop"]].iterrows():
        events.append((rr["ts"], "30분 이상 정지 후 재가동", "stop", C["ink3"]))
    if show_label:
        for _, rr in h[h["y"] == 1].iterrows():
            caught = "검사에 포함" if rr["insp"] else "검사 밖"
            events.append((rr["ts"], f"[검증] 실제 불량 {rr['reason'] if isinstance(rr['reason'], str) else ''} · {caught}", "inspect", C["sel"]))
    events = sorted(events, key=lambda e: e[0], reverse=True)[:9]
    components.html(board_html(p, h, stt, sub, r, events, kpi, THR[p], queue), height=height, scrolling=False)


def results_panel(clock_key):
    """검사 대기열의 샷에 검사 결과를 입력하고 기록을 CSV로 내보낸다. 불량을 입력하면 앞뒤 10샷 추가 검사가 대기열에 생긴다."""
    @st.fragment
    def panel():
        clock = st.session_state[clock_key]
        day = clock.normalize()
        rows = []
        for p, g in data.items():
            h = g[(g["ts"] >= day) & (g["ts"] <= clock) & (g["insp"] != "") & (g["insp_at"] <= clock)]
            for _, rr in h.iterrows():
                k = shot_key(p, rr["ts"])
                rows.append({"key": k, "라인": p, "샷 시각": rr["ts"].strftime("%H:%M:%S"), "검사 사유": rr["insp"],
                             "결과": st.session_state.results.get(k, {}).get("결과", "대기"), "_p": PRIORITY[rr["insp"]], "_ts": rr["ts"]})
        st.markdown(f"<div style='font-weight:600;font-size:15px;margin:8px 0 4px'>검사 결과 입력 · {clock:%Y-%m-%d %H:%M} 기준</div>"
                    f"<div style='font-size:12.5px;color:{C['ink2']};margin-bottom:6px'>불량(가스·미성형·기타)을 입력하면 같은 날 앞뒤 10샷이 "
                    "'불량 확인 후 추가' 사유로 대기열에 들어갑니다.</div>", unsafe_allow_html=True)
        c = st.columns([5, 1.3, 1.6], vertical_alignment="bottom")
        if not rows:
            c[0].caption("지금 시점까지 검사 대상이 없습니다.")
        else:
            df = pd.DataFrame(rows).sort_values(["결과", "_p", "_ts"], key=lambda x: x.ne("대기") if x.name == "결과" else x,
                                                ascending=[True, True, False]).head(30)
            with c[0].form("result_form", border=False):
                ed = st.data_editor(df[["key", "라인", "샷 시각", "검사 사유", "결과"]], hide_index=True, use_container_width=True, height=260,
                                    column_config={"key": None, "결과": st.column_config.SelectboxColumn("결과", options=RESULTS, required=True)},
                                    disabled=["라인", "샷 시각", "검사 사유"], key=f"ed_{clock_key}")
                if st.form_submit_button("결과 저장", icon=":material/save:"):
                    now = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
                    for _, e in ed.iterrows():
                        if e["결과"] != "대기":
                            src = df.loc[df["key"] == e["key"]].iloc[0]
                            st.session_state.results[e["key"]] = {"라인": e["라인"], "샷 시각": src["_ts"].strftime("%Y-%m-%d %H:%M:%S"),
                                                                  "검사 사유": e["검사 사유"], "결과": e["결과"], "입력 시각": now}
                        else:
                            st.session_state.results.pop(e["key"], None)
                    st.rerun(scope="app")
        c[1].button("새로 고침", icon=":material/refresh:", use_container_width=True, key=f"rf_{clock_key}")
        log = pd.DataFrame(list(st.session_state.results.values()), columns=["라인", "샷 시각", "검사 사유", "결과", "입력 시각"])
        c[2].download_button("검사 기록 내보내기", log.sort_values("샷 시각").to_csv(index=False).encode("utf-8-sig"),
                             file_name="inspection_log.csv", mime="text/csv", icon=":material/download:", use_container_width=True,
                             disabled=log.empty, key=f"dl_{clock_key}")
    panel()


MODES = {"live": ":material/sensors: 실시간", "demo": ":material/tune: 데모 확인"}
mode = st.segmented_control("화면", list(MODES), default="live", format_func=MODES.get, key="mode", label_visibility="collapsed") or "live"

if mode == "live":
    @st.fragment(run_every=TICK)
    def live():
        st.session_state.clock = clock = advance(st.session_state.clock)
        right = (f"<span style='display:inline-flex;align-items:center;gap:6px;font-size:12.5px;color:{C['ink2']}'>"
                 f"<span style='width:8px;height:8px;border-radius:50%;background:{C['bad']};display:inline-block;animation:pl 1.6s infinite'></span>"
                 f"실측 흐름 재생 중</span><br><span style='font-family:IBM Plex Mono,monospace;font-size:20px;font-weight:600'>{clock:%H:%M:%S}</span>"
                 "<style>@keyframes pl{0%,100%{opacity:1}50%{opacity:.25}}</style>")
        render(clock, "line_live", right)
    live()
    results_panel("clock")

else:
    days = pd.concat([g.groupby("date").agg(shots=("ts", "size"), warns=("warn", "sum"), bad=("y", lambda x: int((x == 1).sum()))).assign(product=p)
                      for p, g in data.items()]).reset_index()
    dsum = days.groupby("date").agg(shots=("shots", "sum"), warns=("warns", "sum"), bad=("bad", "sum"), lines=("product", lambda x: ", ".join(x)))
    dsum = dsum[dsum["shots"] >= 200]
    st.session_state.setdefault("demo_playing", False)
    ctl = st.columns([3, 2.2, 1.6, 1.6], vertical_alignment="bottom")
    show_label = ctl[3].toggle("실제 라벨 보기", False, help="재생 데이터에 기록된 실제 불량을 대기열·이벤트에 표시 (검증용)")
    labels = {d: f"{d:%Y-%m-%d} · {r.lines} · {r.shots:,}샷 · 경보 {r.warns}" + (f" · 실제 불량 {r.bad}" if show_label and r.bad else "")
              for d, r in dsum.iterrows()}
    dday = ctl[0].selectbox("운영일", list(labels), index=list(labels).index(dsum.eval("warns + 5 * bad").idxmax()), format_func=labels.get)
    speed = ctl[1].select_slider("재생 속도", [30, 60, 180, 600, 1800], value=180, format_func=lambda x: f"×{x}")
    g_day = {p: g[g["date"] == dday] for p, g in data.items()}
    t0 = min(g["ts"].min() for g in g_day.values() if len(g))
    t1 = max(g["ts"].max() for g in g_day.values() if len(g))
    if st.session_state.get("demo_day") != dday:
        st.session_state.update(demo_day=dday, demo_clock=t0 + pd.Timedelta(minutes=30), demo_playing=False)
    with ctl[2]:
        b = st.columns(3)
        if b[0].button("", icon=":material/pause:" if st.session_state.demo_playing else ":material/play_arrow:", use_container_width=True,
                       help="재생 / 일시정지", key="d_play"):
            st.session_state.demo_playing = not st.session_state.demo_playing
            st.rerun()
        if b[1].button("", icon=":material/skip_next:", use_container_width=True, help="다음 경보로 이동", key="d_next"):
            nxt = [g.loc[(g["ts"] > st.session_state.demo_clock) & g["warn"], "ts"].min() for g in g_day.values() if len(g)]
            nxt = [x for x in nxt if pd.notna(x)]
            if nxt:
                st.session_state.demo_clock = min(nxt) + pd.Timedelta(seconds=1)
        if b[2].button("", icon=":material/first_page:", use_container_width=True, help="그날 처음으로", key="d_first"):
            st.session_state.demo_clock = t0

    @st.fragment(run_every=1.0 if st.session_state.demo_playing else None)
    def demo():
        if st.session_state.demo_playing:
            st.session_state.demo_clock = min(st.session_state.demo_clock + pd.Timedelta(seconds=speed), t1)
            if st.session_state.demo_clock >= t1:
                st.session_state.demo_playing = False
        clock = st.session_state.demo_clock
        frac = float((clock - t0) / max(t1 - t0, pd.Timedelta(seconds=1)))
        right = (f"<span style='font-size:12.5px;color:{C['ink2']}'>데모 재생 · {dday:%Y-%m-%d} · {100 * frac:.0f}%</span>"
                 f"<br><span style='font-family:IBM Plex Mono,monospace;font-size:20px;font-weight:600'>{clock:%H:%M:%S}</span>")
        render(clock, "line_demo", right, show_label=show_label)
    demo()
    results_panel("demo_clock")
