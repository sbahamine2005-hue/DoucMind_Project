import streamlit as st

from ui.state import load_thread

st.title("History")

conversations = st.session_state.conversations
if not conversations:
    st.info("No conversations yet. Start one in Chat.", icon=":material/forum:")
    if st.button("Go to Chat", icon=":material/chat:"):
        st.switch_page("app_pages/my_chatpage.py")
    st.stop()

for thread_id, conv in sorted(conversations.items(), key=lambda x: x[1]["updated"], reverse=True):
    with st.container(border=True):
        st.text(conv["title"])
        st.caption(f"{conv['updated']} · {len(conv['messages'])} messages · {thread_id[:8]}")
        with st.expander("Preview"):
            for message in conv["messages"]:
                st.caption(message["role"].title())
                st.markdown(message["content"])
        if st.button("Open in Chat", key=f"open_{thread_id}", icon=":material/open_in_new:"):
            load_thread(thread_id)
            st.switch_page("app_pages/my_chatpage.py")
