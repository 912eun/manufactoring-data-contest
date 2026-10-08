"""대시보드 진입점. streamlit run app/streamlit_app.py
  경보 콘솔 (app/console.py)      : 현장 작업자 화면 — 실측 흐름 재생, 설비 신호등, 경보 원인 후보, 검사 대기열·결과 입력
  분석·실험 보고서 (app/report.py): 시뮬레이터·검증 결과 표
"""
import streamlit as st

st.set_page_config(page_title="사출 공정 경보", page_icon="🚨", layout="wide")
st.navigation([st.Page("console.py", title="경보 콘솔", icon="🚨", default=True),
               st.Page("report.py", title="분석·실험 보고서", icon="📊")]).run()
