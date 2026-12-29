import streamlit as st

from ui.state import new_thread

NAV = [
    ("Home", "app_pages/home.py", ":material/home:"),
    ("Chat", "app_pages/my_chatpage.py", ":material/chat:"),
    ("Tools", "app_pages/tools.py", ":material/build:"),
    ("History", "app_pages/history.py", ":material/history:"),
    ("Tracing", "app_pages/tracing.py", ":material/data_usage:"),
]

CSS = """
<style>
.stApp { background: #0B0F17; }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stSidebar"] { background: #111827; border-right: 1px solid #233044; }
[data-testid="stBottomBlockContainer"] { background: #0B0F17; }

.stButton button {
    background: #111827; border: 1px solid #233044; border-radius: 10px; color: #E6EDF8;
    transition: transform .2s, background .2s, border-color .2s, box-shadow .2s;
}
.stButton button:hover {
    background: #233044; border-color: #22D3EE; color: #22D3EE;
    box-shadow: 0 0 14px rgba(34,211,238,.30);
}
.stButton button[kind="primary"] { background: #06B6D4; border-color: #22D3EE; color: #0B0F17; }

[data-testid="stVerticalBlockBorderWrapper"] { border-color: #233044; }
[data-testid="stMetric"] {
    background: #111827; border: 1px solid #233044; border-radius: 12px; padding: 12px 16px;
}

/* Home cards */
[class*="st-key-card_"] button { min-height: 170px; border-radius: 16px; }
[class*="st-key-card_"] button:hover { transform: translateY(-5px); }
[class*="st-key-card_"] button p { font-size: 1.05rem; }
[class*="st-key-card_"] button [data-testid="stIconMaterial"] { font-size: 2.4rem; color: #22D3EE; }

/* Chat: hide the user's avatar and push their message to the right */
[data-testid="stChatMessageAvatarUser"] { display: none; }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    width: fit-content; max-width: 80%; margin-left: auto;
}
</style>
"""

def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def render_sidebar(current: str):
    with st.sidebar:
        st.title("DoucMind")
        for title, path, icon in NAV:
            kind = "primary" if title == current else "secondary"
            if st.button(title, key=f"nav_{title}", icon=icon, type=kind, width="stretch"):
                st.switch_page(path)

        if current == "Chat":
            st.divider()
            if st.button("New Chat", key="nav_new", icon=":material/add_comment:", width="stretch"):
                new_thread()
                st.rerun()
            #st.caption(f"Active thread: `{st.session_state.thread_id[:8]}`")
