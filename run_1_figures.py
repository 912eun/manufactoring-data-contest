"""보고서 1장 EDA 그림 생성 진입점: python run_1_figures.py

run_preprocess.py·run_splits.py가 만든 outputs/data/, outputs/splits/를 읽어 outputs/figures/에 PNG 8장을 만든다.
(1.6.3 그림만 원본 unlabeled_data.csv.gz를 다시 읽는다.)
  fig_1.2.5_production_timeline.png  CN7·RG3 생산 구간, 전체와 라벨·외삽 기간 확대 (1.2.5)
  fig_1.4.1_setting_fingerprint.png  클램프 열림 위치 × 사출 시간 — 세팅 지문 (1.4.1)
  fig_1.4.2_drift_over_time.png      품목별 주요 공정값 일별 중앙값, 3~11월 (1.4.2)
  fig_1.4.3_two_record_streams.png   두 기록 흐름 (1.4.3)
  fig_1.5.3_rpm_scale_change.png     평균 RPM 기록 배율 변경, 보정 전 원본 값 (1.5.3)
  fig_1.5.4_good_vs_defect.png       라벨 기간 양품·불량 분포, 품목별 차이 상위 4변수 (1.5.4)
  fig_1.5.4_variable_ranking.csv     위 그림의 변수 순위 표
  fig_1.6.3_unlabeled_waterfall.png  미라벨 단계별 행 수 (1.6.3)
  fig_1.7.4_defects_by_block.png     라벨 기간 블록별 샷 수와 불량 위치 (1.7.4)
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.config import BLOCK_GAP_MIN, FEATS, OUT_DIR, RPM_CHANGE

DATA = OUT_DIR / "data"
FIG_DIR = OUT_DIR / "figures"
LABEL_START, LABEL_END = pd.Timestamp("2020-10-16"), pd.Timestamp("2020-10-24")
# ---------------------------------------------------------------- 색 (모든 그림 공통, 역할별로 하나씩)
NAVY = "#506494"        # 주 색: CN7, 평균 RPM, 제품 기록, 합계 막대
MID = "#8B9BBB"         # 보조 파랑: 최대 RPM, 다른 설비 기록
LIGHT = "#B0BCD7"       # 연한 파랑: 블록·감소분 막대, 양품 점, 라벨 기간 음영
MUSTARD = "#D9A25F"     # RG3 (CN7과 나란히 비교할 때 대비되는 색)
BRICK = "#C0504D"       # 강조: 불량에만 쓴다
GREY = "#8A8F98"        # 보조선·상자 수염·범례 기호
EXT_SHADE = "#E9E4DA"   # 외삽 기간 음영
LABEL_SHADE_ALPHA = 0.45
INK, SUBTLE = "#222222", "#666666"
PRODUCT_COLOR = {"CN7": NAVY, "RG3": MUSTARD}
SETTING_COLOR = {  # CN7·RG3는 품목 색, 다른 금형(X·BC3·JX1)은 채도를 낮춘 구분 색
    "CN7": NAVY, "RG3": MUSTARD, "BC3": "#8C8C5A", "JX1": "#9AA0A6",
    "X1": "#6A9F7E", "X2": "#C4877A", "X3": "#5FA3B0", "X4": "#9C6B98",
}
FIG_W = 10  # 문서에서 글자 크기가 같게 보이도록 모든 그림 폭을 맞춘다 (인치)
LABEL_OFFSET = {"X1": (-10, 8), "X4": (8, -18), "BC3": (-12, 8), "JX1": (-10, 6), "CN7": (-10, 6),
                "X2": (-10, 6)}  # 라벨 겹침 방지 (pt)
POINT_SIZE = 32  # 1.4.1 산점도 점 크기 (면적, pt²)
GAP_DAYS = 7  # 일별 선 그래프에서 이보다 긴 무기록 구간은 선을 끊는다
TOP_N = 4


def _korean_font() -> str:
    names = {f.name for f in matplotlib.font_manager.fontManager.ttflist}
    return next((n for n in ("Malgun Gothic", "AppleGothic", "NanumGothic") if n in names), "DejaVu Sans")


plt.rcParams.update({
    "font.family": _korean_font(),
    "font.size": 9.5,
    "axes.unicode_minus": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#888888",
    "axes.labelcolor": INK,
    "axes.titlesize": 10,
    "axes.titlelocation": "left",
    "axes.grid": True,
    "axes.axisbelow": True,  # 격자는 막대·점 뒤로
    "grid.color": "#E3E3E3",
    "grid.linewidth": 0.8,
    "xtick.color": "#444444",
    "ytick.color": "#444444",
    "text.color": INK,
    "legend.frameon": False,
    "legend.fontsize": 9,
    "figure.dpi": 110,
    "savefig.dpi": 200,
})


def _title(fig: plt.Figure, text: str) -> None:
    """모든 그림의 제목: 왼쪽 정렬, 같은 크기·굵기."""
    fig.suptitle(text, x=0.01, ha="left", fontsize=11.5, fontweight="bold")


def _label_shade(ax, start, end) -> None:
    ax.axvspan(start, end, color=LIGHT, alpha=LABEL_SHADE_ALPHA, lw=0, zorder=0)


def load_all_shots() -> pd.DataFrame:
    """라벨·미라벨·외삽 샷 (CN7·RG3 세팅만)을 시간 순서로 합친다."""
    parts = []
    for name, period in (("unlabeled_shots", "미라벨"), ("labeled_shots", "라벨"), ("external_shots", "외삽")):
        d = pd.read_parquet(DATA / f"{name}.parquet")
        parts.append(d.assign(period=period))
    return pd.concat(parts, ignore_index=True).sort_values("ts")


def _fmt_gap(td: pd.Timedelta) -> str:
    hours = td.total_seconds() / 3600
    return f"{hours:.1f}시간" if hours < 24 else f"{hours / 24:.1f}일"


def fig_production_timeline(shots: pd.DataFrame) -> None:
    """1.2.5: CN7·RG3 생산 구간(전처리 후, 지문으로 판별된 행만). 위 = 전체, 아래 = 라벨·외삽 기간 확대.
    막대 = 같은 품목 샷이 BLOCK_GAP_MIN분 넘게 끊기지 않은 구간."""
    s = shots[["product", "ts", "period"]].assign(product=lambda d: d["product"].astype(str))
    s = s.sort_values("ts").reset_index(drop=True)
    new = (s["product"] != s["product"].shift()) | (s["ts"].diff() > pd.Timedelta(minutes=BLOCK_GAP_MIN))
    segs = (s.assign(seg=new.astype(int).cumsum()).groupby("seg")
            .agg(product=("product", "first"), start=("ts", "min"), end=("ts", "max")).reset_index(drop=True))
    spans = {(p, per): (g["ts"].min(), g["ts"].max())
             for (p, per), g in s[s["period"] != "미라벨"].groupby(["product", "period"])}
    zoom = (pd.Timestamp("2020-10-04"), pd.Timestamp("2020-11-07"))
    print(f"  생산 구간 {len(segs)}개 · " + ", ".join(f"{p} {per} {a:%m/%d}~{b:%m/%d}" for (p, per), (a, b) in spans.items()))

    fig, (top, bot) = plt.subplots(2, 1, figsize=(FIG_W, 6.2), gridspec_kw={"height_ratios": [1, 1.25], "hspace": 0.45})
    lanes = {"CN7": 1, "RG3": 0}
    for ax, min_days in ((top, 0.6), (bot, 0.04)):  # 아주 짧은 구간도 보이도록 최소 폭
        for p in lanes:
            _label_shade(ax, *spans[(p, "라벨")])
            ax.axvspan(*spans[(p, "외삽")], color=EXT_SHADE, lw=0, zorder=0)
        for _, r in segs.iterrows():
            width = max((r["end"] - r["start"]).total_seconds() / 86400, min_days)
            ax.barh(lanes[r["product"]], width, left=mdates.date2num(r["start"]), height=0.6,
                    color=PRODUCT_COLOR[r["product"]], lw=0, zorder=2)
        ax.set_yticks(list(lanes.values()), list(lanes.keys()))
        ax.set_ylim(-0.7, 1.7)
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)

    top.set_xlim(segs["start"].min() - pd.Timedelta(days=4), segs["end"].max() + pd.Timedelta(days=4))
    top.xaxis.set_major_locator(mdates.MonthLocator())
    top.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{mdates.num2date(v).month}월"))
    top.set_title("전체 (2020-03 ~ 2020-11)")

    bot.set_xlim(*zoom)
    bot.xaxis.set_major_locator(mdates.DayLocator(interval=2))
    bot.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d"))
    bot.set_title(f"확대: {zoom[0]:%m/%d} ~ 11/06 (라벨·외삽 기간)")
    for (p, per), (a, b) in spans.items():
        bot.text(a + (b - a) / 2, 1.55, f"{p} {per}", ha="center", va="center", fontsize=8.5, color=SUBTLE)
    z = segs[segs["end"] >= zoom[0]].reset_index(drop=True)
    for prev, cur in zip(z.iloc[:-1].itertuples(), z.iloc[1:].itertuples()):
        if cur.product != prev.product:  # 금형 교체: 앞 품목 마지막 샷 → 다음 품목 첫 샷 사이 공백
            bot.text(cur.start, lanes[cur.product] - 0.47, f"{prev.product}→{cur.product} 공백 {_fmt_gap(cur.start - prev.end)}",
                     ha="center", va="top", fontsize=8, color=SUBTLE)

    handles = [plt.Rectangle((0, 0), 1, 1, color=PRODUCT_COLOR[p], label=p) for p in lanes] + \
              [plt.Rectangle((0, 0), 1, 1, color=LIGHT, alpha=LABEL_SHADE_ALPHA, label="대회 라벨 기간"),
               plt.Rectangle((0, 0), 1, 1, color=EXT_SHADE, label="외삽셋 기간")]
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.04))
    # fig.text(0.01, -0.07, f"막대 = 같은 품목 샷이 {BLOCK_GAP_MIN}분 넘게 끊기지 않은 생산 구간 · "
    #          "전처리 후 기록(다른 설비 기록·다른 금형 기록 제외)", fontsize=8, color="#666")
    _title(fig, "650톤-우진2호기 CN7·RG3 생산 구간")
    save(fig, "fig_1.2.5_production_timeline.png", tight=False)


def fig_setting_fingerprint(shots: pd.DataFrame) -> None:
    """1.4.1: 클램프 열림 위치(지문) × 사출 시간. 색 = 실제 세팅, 모양 = 기록된 품목명."""
    foreign = pd.read_parquet(DATA / "set_aside" / "foreign_setting_rows.parquet")
    foreign = foreign[(foreign["setting"] != "unknown") & ~foreign["second_stream"]]
    cols = ["product", "setting", "Clamp_Open_Position", "Injection_Time"]
    d = pd.concat([shots[cols], foreign[cols]], ignore_index=True)
    d = d[d["setting"] != "unknown"]

    fig, ax = plt.subplots(figsize=(FIG_W, 5.6))
    markers = {"CN7": "o", "RG3": "^"}
    for (setting, prod), g in d.groupby(["setting", "product"]):
        ax.scatter(g["Clamp_Open_Position"], g["Injection_Time"], s=POINT_SIZE, alpha=0.35,
                   color=SETTING_COLOR.get(setting, "#444"), marker=markers[prod],
                   linewidths=0, rasterized=True)
    for setting, g in d.groupby("setting"):
        x, y = g["Clamp_Open_Position"].median(), g["Injection_Time"].median()
        names = "·".join(sorted(g["product"].unique()))
        label = f"{setting} 추정\n({names}으로 기록)"  # 앞 = 지문으로 판별한 금형, 괄호 = 데이터의 품목명
        ax.annotate(label, (x, y), xytext=LABEL_OFFSET.get(setting, (8, 6)), textcoords="offset points",
                    ha="right" if LABEL_OFFSET.get(setting, (1, 0))[0] < 0 else "left", fontsize=9,
                    fontweight="bold", color=SETTING_COLOR.get(setting, "#444"))
        print(f"  {setting:4s} n={len(g):6,d}  클램프 중앙값 {x:7.2f}  사출 시간 중앙값 {y:5.2f}초  기록명 {names}")

    ax.set_xscale("log")
    ax.set_xticks([1, 2, 5, 10, 20, 50, 100, 200, 500])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel("Clamp_Open_Position (로그 눈금)")
    ax.set_ylabel("Injection_Time (초)")
    handles = [plt.Line2D([], [], marker=m, ls="", color=GREY, label=f"{p}")
               for p, m in markers.items()]
    ax.legend(handles=handles, title="기록된 품목명", title_fontsize=9, alignment="left", loc="upper left")
    # ax.set_title("세팅마다 클램프 열림 위치가 다르다 — 같은 품목명 아래 다른 금형이 섞여 있다",
    #              loc="left", fontsize=11)
    save(fig, "fig_1.4.1_setting_fingerprint.png")


def fig_drift_over_time(shots: pd.DataFrame) -> None:
    """1.4.2: 같은 세팅 안에서도 공정값이 시간에 따라 바뀐다 (일별 중앙값, 라벨 기간 음영)."""
    variables = [("Cycle_Time", "사이클 시간 (초)"), ("Barrel_Temperature_1", "배럴 온도 1 (℃)"),
                 ("Filling_Time", "충전 시간 (초)")]
    by_day = shots.assign(day=shots["ts"].dt.floor("D")).groupby(["product", "day"])
    daily = by_day[[v for v, _ in variables]].median()
    # 클램프 위치는 설정값(이산)이라 중앙값 대신 그날 가장 많이 쓴 값 — 두 값이 섞인 날에 가짜 중간값이 생기지 않게
    daily["Clamp_Open_Position"] = by_day["Clamp_Open_Position"].agg(lambda x: x.round(2).mode().iloc[0])
    daily = daily.reset_index()

    # 클램프: CN7(약 650)과 RG3(1.6~4.6)의 눈금이 달라 로그로도 CN7의 652↔648이 안 보이므로 축을 위아래로 나눈다
    fig = plt.figure(figsize=(FIG_W, 9.5))
    gs = fig.add_gridspec(4, 1, height_ratios=[1, 1, 1, 1.1], hspace=0.18, top=0.95, bottom=0.05)
    axes = [fig.add_subplot(gs[i]) for i in range(3)]
    clamp_gs = gs[3].subgridspec(2, 1, hspace=0.06)
    clamp_top, clamp_bot = fig.add_subplot(clamp_gs[0]), fig.add_subplot(clamp_gs[1])
    panels = [(ax, var) for ax, (var, _) in zip(axes, variables)] + \
             [(clamp_top, "Clamp_Open_Position"), (clamp_bot, "Clamp_Open_Position")]
    for ax, var in panels:
        _label_shade(ax, LABEL_START, LABEL_END)
        for prod, g in daily.groupby("product"):
            # 기록이 없는 긴 구간은 이어 그리지 않는다 (NaN 행을 끼워 선을 끊음)
            gap = g["day"].diff() > pd.Timedelta(days=GAP_DAYS)
            breaks = g.loc[gap, ["day"]].assign(day=lambda b: b["day"] - pd.Timedelta(days=1))
            g = pd.concat([g, breaks]).sort_values("day")
            ax.plot(g["day"], g[var], marker="o", ms=2.5, lw=1.2, color=PRODUCT_COLOR[prod], label=prod)
    for ax, (_, label) in zip(axes, variables):
        ax.set_ylabel(label)

    clamp_top.set_ylim(645, 655)
    clamp_top.set_yticks([648, 652], ["648", "652"])
    clamp_bot.set_ylim(1, 5.3)
    clamp_bot.set_yticks([1.64, 2.63, 4.63], ["1.64", "2.63", "4.63"])
    clamp_top.spines["bottom"].set_visible(False)
    clamp_top.tick_params(axis="x", length=0)
    for ax, y in ((clamp_top, 0), (clamp_bot, 1)):  # 축이 끊겼다는 표시(사선)
        ax.plot([-0.008, 0.008], [y - 0.06, y + 0.06], transform=ax.transAxes, color=GREY, lw=1, clip_on=False)
    clamp_top.set_ylabel("클램프 열림 위치")
    clamp_top.yaxis.set_label_coords(-0.065, -0.03)

    all_axes = axes + [clamp_top, clamp_bot]
    for ax in all_axes:
        ax.set_xlim(daily["day"].min() - pd.Timedelta(days=5), daily["day"].max() + pd.Timedelta(days=5))
        ax.xaxis.set_major_locator(mdates.MonthLocator())
        if ax is not clamp_bot:
            ax.tick_params(axis="x", labelbottom=False)
    fig.align_ylabels(all_axes)
    axes[0].text(LABEL_START, 1.02, "라벨 기간 10/16~10/23", transform=axes[0].get_xaxis_transform(),
                 fontsize=9, color=NAVY)
    axes[0].legend(loc="upper left", ncol=2)
    clamp_bot.xaxis.set_major_formatter(
        matplotlib.ticker.FuncFormatter(lambda v, _: f"{mdates.num2date(v).month}월"))
    _title(fig, "세팅 내 공정값의 시기별 변화 (일별 중앙값)")
    save(fig, "fig_1.4.2_drift_over_time.png", tight=False)


def rank_variables(lab: pd.DataFrame) -> pd.DataFrame:
    """품목별로 양품·불량을 가장 잘 가르는 변수 순위. 효과 = |AUC - 0.5| (방향 무관, 분포 가정 없음)."""
    rows = []
    for prod, g in lab.groupby("product"):
        for var in FEATS:
            if g[var].nunique() < 2:
                continue
            auc = roc_auc_score(g["y"], g[var])
            rows.append({"product": prod, "variable": var, "auc": auc, "effect": abs(auc - 0.5),
                         "good_median": g.loc[g["y"] == 0, var].median(),
                         "defect_median": g.loc[g["y"] == 1, var].median()})
    return pd.DataFrame(rows).sort_values(["product", "effect"], ascending=[True, False])


def fig_good_vs_defect() -> None:
    """1.5.4: 라벨 기간 양품·불량 분포. 품목별 차이가 큰 상위 4변수."""
    lab = pd.read_parquet(DATA / "labeled_shots.parquet")
    ranking = rank_variables(lab)
    ranking.to_csv(FIG_DIR / "fig_1.5.4_variable_ranking.csv", index=False, encoding="utf-8-sig")

    products = sorted(lab["product"].unique())
    fig, axes = plt.subplots(len(products), TOP_N, figsize=(FIG_W, 6))
    rng = np.random.default_rng(42)
    for r, prod in enumerate(products):
        g = lab[lab["product"] == prod]
        top = ranking[ranking["product"] == prod].head(TOP_N)
        print(f"  {prod} 양품 {int((g['y'] == 0).sum())}샷 · 불량 {int(g['y'].sum())}샷")
        for c, (_, t) in enumerate(top.iterrows()):
            ax = axes[r, c]
            groups = [g.loc[g["y"] == 0, t["variable"]], g.loc[g["y"] == 1, t["variable"]]]
            ax.boxplot(groups, widths=0.5, showfliers=False,
                       medianprops={"color": INK}, boxprops={"color": GREY},
                       whiskerprops={"color": GREY}, capprops={"color": GREY})
            for i, (vals, color) in enumerate(zip(groups, [MID, BRICK]), start=1):
                ax.scatter(i + rng.uniform(-0.15, 0.15, len(vals)), vals, s=8 if i == 1 else 18,
                           alpha=0.4 if i == 1 else 0.9, color=color, linewidths=0, zorder=3)
            ax.set_xticks([1, 2], ["양품", "불량"])
            ax.set_title(f"{prod} · {t['variable']}\nAUC {t['auc']:.2f}", fontsize=8.5, loc="center")
            ax.grid(axis="x", visible=False)
            print(f"    {t['variable']:26s} AUC {t['auc']:.3f}  양품 중앙값 {t['good_median']:.2f}  "
                  f"불량 중앙값 {t['defect_median']:.2f}")
    _title(fig, "양품·불량 분포 비교 (AUC 0.5 = 구분력 없음)")
    save(fig, "fig_1.5.4_good_vs_defect.png")


def fig_rpm_scale_change() -> None:
    """1.5.3: 보정 전(rpm_raw)에는 평균 RPM이 최대보다 10배 크다가 RPM_CHANGE 이후 정상이 된다.
    오른쪽은 보정 후(Average_Screw_RPM, 변경 전 ÷10) — 모든 날 평균 < 최대가 성립하는지 보여준다."""
    rows = pd.concat([pd.read_parquet(DATA / f"{n}_rows.parquet") for n in ("labeled", "external")])
    rows = rows[rows["setting_ok"] & ~rows["second_stream"]]
    daily = (rows.assign(day=rows["ts"].dt.floor("D"))
             .groupby(["product", "day"])[["rpm_raw", "Average_Screw_RPM", "Max_Screw_RPM"]]
             .median().reset_index())
    pre, post = rows[rows["ts"] < RPM_CHANGE], rows[rows["ts"] >= RPM_CHANGE]
    last_old, first_new = pre["ts"].max(), post["ts"].min()
    ok_days = int((daily["Average_Screw_RPM"] < daily["Max_Screw_RPM"]).sum())
    print(f"  변경 전 마지막 {last_old} · 변경 후 첫 기록 {first_new} · 보정 후 평균<최대 {ok_days}/{len(daily)}일")
    print(daily.round({"rpm_raw": 2, "Average_Screw_RPM": 2, "Max_Screw_RPM": 2}).to_string(index=False))

    fig, (left, right) = plt.subplots(1, 2, figsize=(FIG_W, 4.2), sharex=True)
    markers = {"CN7": "o", "RG3": "s"}
    for ax, avg_col in ((left, "rpm_raw"), (right, "Average_Screw_RPM")):
        for prod, g in daily.groupby("product"):  # 색 = 품목, 채움 = 평균 / 빈 점 = 최대
            ax.scatter(g["day"], g["Max_Screw_RPM"], marker=markers[prod], s=60, facecolors="none",
                       edgecolors=PRODUCT_COLOR[prod], linewidths=1.4, zorder=3)
            ax.scatter(g["day"], g[avg_col], marker=markers[prod], s=30, color=PRODUCT_COLOR[prod], zorder=4)
        ax.axvline(RPM_CHANGE, color=GREY, ls="--", lw=1)
        ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO))
        ax.xaxis.set_major_formatter(
            matplotlib.ticker.FuncFormatter(lambda v, _: f"{mdates.num2date(v):%m/%d}".lstrip("0")))

    left.set_ylim(0, 330)
    left.set_ylabel("RPM (일별 중앙값)")
    left.set_title("보정 전: 10/28 이전엔 평균이 최대보다 약 10배 큼 (불가능)", fontsize=9.5)
    left.annotate(f"기록 방식 변경\n{last_old:%m/%d %H:%M} 이후\n{first_new:%m/%d %H:%M} 이전",
                  (RPM_CHANGE, 170), xytext=(6, 0), textcoords="offset points", fontsize=8.5, va="center")
    right.set_ylim(28.5, 31.5)
    right.set_title(f"보정 후: {len(daily)}일 모두 평균 < 최대", fontsize=9.5)
    for prod, g in daily.groupby("product"):
        last = g.iloc[-1]
        right.annotate(prod, (last["day"], last["Average_Screw_RPM"]), xytext=(8, -3),
                       textcoords="offset points", fontsize=8.5, color=PRODUCT_COLOR[prod])

    handles = [plt.Line2D([], [], marker="o", ls="", color=GREY, label="평균 RPM"),
               plt.Line2D([], [], marker="o", ls="", ms=8, mfc="none", mec=GREY, mew=1.4, label="최대 RPM"),
               plt.Line2D([], [], marker="o", ls="", color=PRODUCT_COLOR["CN7"], label="CN7"),
               plt.Line2D([], [], marker="s", ls="", color=PRODUCT_COLOR["RG3"], label="RG3")]
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.06))
    _title(fig, "평균 RPM 보정 전·후 비교")
    save(fig, "fig_1.5.3_rpm_scale_change.png")


def fig_two_record_streams() -> None:
    """1.4.3: 같은 CN7 품목명 아래 60초 간격(제품)과 36초 간격(0값 행) 기록이 같은 10분에 엇갈려 쌓인다.
    점 하나 = 기록 하나(제품은 샷 하나). 두 기록을 줄로 나눠 간격 차이가 보이게 한다."""
    start, end = pd.Timestamp("2020-10-17 02:00"), pd.Timestamp("2020-10-17 02:10")
    prod = pd.read_parquet(DATA / "unlabeled_shots.parquet")
    other = pd.read_parquet(DATA / "set_aside" / "second_stream_rows.parquet")
    pick = lambda d: d[(d["product"] == "CN7") & (d["ts"] >= start) & (d["ts"] < end)].sort_values("ts")
    prod, other = pick(prod), pick(other)

    fig, ax = plt.subplots(figsize=(FIG_W, 3.4))
    lanes = [(1, prod, "제품 기록", NAVY), (0, other, "다른 설비 기록", MID)]
    ylabels = []
    for y, d, name, color in lanes:
        ax.axhline(y, color="#D5D5D5", lw=1, zorder=1)
        ax.scatter(d["ts"], [y] * len(d), s=70, color=color, edgecolors="white", linewidths=0.6, zorder=3)
        gap = d["ts"].diff().dt.total_seconds().median()
        # 첫 두 점 사이에 간격 괄호
        x0, x1 = d["ts"].iloc[0], d["ts"].iloc[1]
        ax.plot([x0, x0, x1, x1], [y + 0.12, y + 0.18, y + 0.18, y + 0.12], color=GREY, lw=1)
        ax.text(x0 + (x1 - x0) / 2, y + 0.22, f"약 {gap:.0f}초", ha="center", va="bottom", fontsize=9)
        ylabels.append(f"{name} {len(d)}개")
        print(f"  {name.splitlines()[0]} {len(d)}개 · 간격 중앙값 {gap:.1f}초 · "
              f"사이클 {d['Cycle_Time'].min():.1f}~{d['Cycle_Time'].max():.1f}초")
    ax.set_yticks([1, 0], ylabels, fontsize=9.5)
    ax.set_ylim(-0.5, 1.6)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(start - pd.Timedelta(seconds=15), end + pd.Timedelta(seconds=15))
    ax.xaxis.set_major_locator(mdates.MinuteLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("2020-10-17 생산 기록")
    _title(fig, "제품 기록과 다른 설비 기록의 간격 차이")
    save(fig, "fig_1.4.3_two_record_streams.png")


def fig_unlabeled_waterfall() -> None:
    """1.6.3: 미라벨 CN7+RG3 원본 행이 전처리 단계별로 얼마나 줄었는가 (P8은 모두 P7과 겹쳐 생략)."""
    from src.cleaning import load_unlabeled_rows  # 원본(unlabeled_data.csv.gz)을 다시 읽는다
    u = load_unlabeled_rows()
    p6 = int(u["second_stream"].sum())
    p7 = int((~u["setting_ok"] & ~u["second_stream"]).sum())
    p9 = int((u["dup_of_labeled"] & u["setting_ok"] & ~u["invalid_cycle"]).sum())
    usable = int(u["usable"].sum())
    assert len(u) - p6 - p7 - p9 == usable, "단계별 제외 행이 겹침 — 폭포 차트 합계가 맞지 않음"
    steps = [("P6 다른 설비 기록", p6), ("P7 세팅 불일치", p7), ("P9 라벨 중복 샷", p9)]
    print(f"  미라벨 {len(u):,} → " + " → ".join(f"{n} -{v:,}" for n, v in steps) + f" → 사용 가능 {usable:,}")

    fig, ax = plt.subplots(figsize=(FIG_W, 4.6))
    labels = ["미라벨 전체"] + [n for n, _ in steps] + ["사용 가능"]
    ax.bar(0, len(u), color=MID, width=0.55)
    ax.text(0, len(u), f"{len(u):,}", ha="center", va="bottom", fontsize=10, fontweight="bold")
    level = len(u)
    for i, (_, v) in enumerate(steps, start=1):
        ax.bar(i, v, bottom=level - v, color="#DADADA", width=0.55)  # 제외분은 연한 회색
        ax.plot([i - 1 + 0.275, i - 0.275], [level, level], color=GREY, ls=":", lw=1)
        ax.text(i, level - v, f"-{v:,}", ha="center", va="top", fontsize=10)  # '−'(U+2212)는 맑은 고딕에서 깨짐
        level -= v
    n = len(labels) - 1
    ax.plot([n - 1 + 0.275, n - 0.275], [level, level], color=GREY, ls=":", lw=1)
    ax.bar(n, usable, color=MID, width=0.55)
    ax.text(n, usable, f"{usable:,} ({usable / len(u):.0%})", ha="center", va="bottom", fontsize=10,
            fontweight="bold")
    ax.set_xticks(range(len(labels)), labels, fontsize=9.5)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_ylabel("행 수")
    ax.grid(axis="x", visible=False)
    _title(fig, "미라벨 데이터 전처리 단계별 행 수 변화")
    save(fig, "fig_1.6.3_unlabeled_waterfall.png")


def fig_defects_by_block() -> None:
    """1.7.4: 라벨 기간 블록(30분 넘게 멈추면 새 블록)별 샷 수와 불량 샷 위치."""
    shots = pd.read_csv(OUT_DIR / "splits" / "shots.csv", parse_dates=["ts"])
    blocks = (shots.groupby(["product", "block_id"])
              .agg(start=("ts", "min"), end=("ts", "max"), n=("ts", "size"), bad=("y", "sum"),
                   events=("event_id", "nunique")).reset_index())
    print(blocks.to_string(index=False))

    fig, ax = plt.subplots(figsize=(FIG_W, 4.8))
    y, yticks, ylabels = 0, [], []
    for prod in sorted(blocks["product"].unique()):  # invert_yaxis로 위에서부터 CN7 b0, b1, RG3 b0…
        for _, b in blocks[blocks["product"] == prod].sort_values("block_id").iterrows():
            ax.barh(y, b["n"], height=0.5, color=LIGHT)
            pos = shots.loc[(shots["product"] == prod) & (shots["block_id"] == b["block_id"])
                            & (shots["y"] == 1), "pos_in_block"]
            ax.vlines(pos, y - 0.32, y + 0.32, color=BRICK, lw=1.6)
            ax.text(b["n"] + 6, y, f"{b['n']}샷 / 불량 {b['bad']} / 사건 {b['events']}", va="center",
                    fontsize=9, color=INK if b["bad"] else GREY)
            yticks.append(y)
            ylabels.append(f"{prod} b{b['block_id']}  {b['start']:%m/%d %H:%M}~{b['end']:%m/%d %H:%M}")
            y += 1
        y += 0.6  # 품목 사이 간격
    ax.set_yticks(yticks, ylabels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, blocks["n"].max() * 1.22)
    ax.set_xlabel("블록 안 샷 순번 (30분 넘게 멈추면 새 블록)")
    ax.grid(axis="y", visible=False)
    ax.plot([], [], color=BRICK, lw=1.6, label="불량 샷")
    ax.legend(loc="lower right")
    _title(fig, "블록별 샷 수와 불량 위치")
    save(fig, "fig_1.7.4_defects_by_block.png")


def save(fig: plt.Figure, name: str, tight: bool = True) -> None:
    if tight:  # 축을 나눈 그림(subgridspec)은 tight_layout과 맞지 않아 여백을 직접 지정한다
        fig.tight_layout()
    fig.savefig(FIG_DIR / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"저장: {FIG_DIR / name}")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    shots = load_all_shots()
    print("[1.2.5] 생산 구간")
    fig_production_timeline(shots)
    print("[1.4.1] 세팅 지문")
    fig_setting_fingerprint(shots)
    print("[1.4.2] 시간에 따른 변화")
    fig_drift_over_time(shots)
    print("[1.5.4] 양품·불량 비교")
    fig_good_vs_defect()
    print("[1.5.3] 평균 RPM 기록 배율")
    fig_rpm_scale_change()
    print("[1.4.3] 두 기록 흐름")
    fig_two_record_streams()
    print("[1.6.3] 미라벨 단계별 행 수")
    fig_unlabeled_waterfall()
    print("[1.7.4] 블록별 불량 위치")
    fig_defects_by_block()


if __name__ == "__main__":
    main()
