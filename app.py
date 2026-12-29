import streamlit as st

from ui.layout import inject_css, render_sidebar
from ui.state import init_state

st.set_page_config(page_title="DoucMind", page_icon=":material/forum:", layout="centered")

pg = st.navigation(
    [
        st.Page("app_pages/home.py", title="Home", default=True),
        st.Page("app_pages/my_chatpage.py", title="Chat"),
        st.Page("app_pages/tools.py", title="Tools"),
        st.Page("app_pages/history.py", title="History"),
        st.Page("app_pages/tracing.py", title="Tracing"),
    ],
    position="hidden",
)

init_state()
inject_css()
render_sidebar(current=pg.title)
pg.run()
