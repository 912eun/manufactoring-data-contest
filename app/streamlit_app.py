"""대시보드 진입점. streamlit run app/streamlit_app.py
  경보 콘솔 (app/console.py)      : 현장 작업자 화면 — 실측 흐름 재생, 사출성형기 부위·공정 단계 이상 표시, 경보 목록, 검사 대기열
  분석·실험 보고서 (app/report.py): 시뮬레이터·검증 결과 표
테마: .streamlit/config.toml (ISA-101 고성능 HMI 방식 — 회색 바탕, 정상은 회색, 색은 이상에만)
"""
import streamlit as st

st.set_page_config(page_title="사출 공정 경보", page_icon=":material/precision_manufacturing:", layout="wide")
st.navigation([st.Page("console.py", title="경보 콘솔", icon=":material/monitor_heart:", default=True),
               st.Page("report.py", title="분석·실험 보고서", icon=":material/analytics:")]).run()
