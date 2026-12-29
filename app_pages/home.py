import streamlit as st

st.title("DoucMind")
st.caption("Ask questions about your documents.")

CARDS = [
    ("chat", "Chat", "Talk with your document", ":material/chat:", "app_pages/my_chatpage.py"),
    ("tracing", "Tracing", "See node runs and latency", ":material/data_usage:", "app_pages/tracing.py"),
    ("tools", "Tools", "Choose an extra ability", ":material/build:", "app_pages/tools.py"),
    ("history", "History", "Reopen past conversations", ":material/history:", "app_pages/history.py"),
]

for row in (CARDS[:2], CARDS[2:]):
    for column, (key, title, subtitle, icon, path) in zip(st.columns(2), row):
        with column:
            if st.button(f"**{title}**\n\n{subtitle}", key=f"card_{key}", icon=icon, width="stretch"):
                st.switch_page(path)
