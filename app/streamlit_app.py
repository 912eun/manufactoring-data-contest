"""대시보드 진입점. streamlit run app/streamlit_app.py
경보 콘솔 (app/console.py) 한 화면만 보여 준다. 실측 흐름을 실시간처럼 계속 재생한다.
분석·실험 보고서 화면(app/report.py)은 메뉴에서 뺐다 (파일은 유지, 직접 실행: streamlit run app/report.py).
테마: .streamlit/config.toml (ISA-101 고성능 HMI 방식 — 회색 바탕, 정상은 회색, 색은 이상에만)
"""
import streamlit as st

st.set_page_config(page_title="사출 공정 경보 콘솔", page_icon=":material/precision_manufacturing:", layout="wide",
                   initial_sidebar_state="collapsed")
st.navigation([st.Page("console.py", title="경보 콘솔", icon=":material/monitor_heart:", default=True)], position="hidden").run()
