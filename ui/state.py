import json
import uuid
from datetime import datetime
from pathlib import Path

import streamlit as st
UPLOAD_DIR = Path("uploads")


HISTORY_FILE: Path | None = Path("chat_history.json")
MAX_TRACES = 200


def _load_history() -> dict:
    if HISTORY_FILE and HISTORY_FILE.exists():
        try:
            return json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            st.warning("The history file could not be read.")
    return {}


def init_state():
    st.session_state.setdefault("thread_id", str(uuid.uuid4()))
    st.session_state.setdefault("messages", [])
    if "conversations" not in st.session_state:
        st.session_state.conversations = _load_history()
    st.session_state.setdefault("traces", [])
    st.session_state.setdefault("enabled_tools", {})
    st.session_state.setdefault("tool_config", {"web": {"results": 3}, "wiki": {"lang": "en"}})


def save_conversation():
    messages = st.session_state.messages
    if not messages:
        return
    st.session_state.conversations[st.session_state.thread_id] = {
        "title": messages[0]["content"][:60],
        "updated": datetime.now().isoformat(timespec="seconds"),
        "messages": list(messages),
    }
    if HISTORY_FILE:
        HISTORY_FILE.write_text(json.dumps(st.session_state.conversations), encoding="utf-8")


def new_thread():
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.messages = []


def load_thread(thread_id: str):
    st.session_state.thread_id = thread_id
    st.session_state.messages = list(st.session_state.conversations[thread_id]["messages"])


def add_trace(trace: dict):
    st.session_state.traces = (st.session_state.traces + [trace])[-MAX_TRACES:]


@st.cache_resource
def get_graph():
    #we import the graph here so the page that dos not need the model open instantly 
    from chat import build_graph
    return build_graph()


def index_pdf(uploaded) -> dict:
    #the same here as befor
    from chat import RAGPipline

    UPLOAD_DIR.mkdir(exist_ok=True)
    path = UPLOAD_DIR / Path(uploaded.name).name   
    path.write_bytes(uploaded.getbuffer())
    return RAGPipline.fill(str(path))