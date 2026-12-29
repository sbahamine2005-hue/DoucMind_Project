import ast
import operator
import os

import streamlit as st
from pathlib import Path

ROOT = Path(__file__).parent.parent  

TOOLS = {
    "web": ("Web search", "Find recent information", "avatar/web_search.png"),
    "wiki": ("Wikipedia", "Get background on a term", "avatar/wikipedia.png"),
    "calc": ("Calculator", "Exact arithmetic", "avatar/calculator_ca.png"),
}
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
       ast.Div: operator.truediv, ast.USub: operator.neg}


def calculate(expression: str) -> float:
    """Safe arithmetic (+ - * /) without eval()."""
    def walk(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in OPS:
            return OPS[type(node.op)](walk(node.left), walk(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in OPS:
            return OPS[type(node.op)](walk(node.operand))
        raise ValueError("Only numbers, + - * / and brackets are allowed.")
    return walk(ast.parse(expression, mode="eval").body)


def toggle(key: str):
    st.session_state.selected_tool = None if st.session_state.selected_tool == key else key


st.title("Tools")
st.caption("Turn on the tools you want. The chat does not use them yet.")

enabled = st.session_state.enabled_tools
config = st.session_state.tool_config

for key, (name, description, icon) in TOOLS.items():
    icon_col, text_col, toggle_col = st.columns([1, 8, 2], vertical_alignment="center")
    if (ROOT / icon).exists():
        icon_col.image(str(ROOT / icon), width=40)
    else:
        icon_col.markdown("## :material/build:")
    text_col.markdown(f"**{name}**")
    text_col.caption(description)

    st.session_state.setdefault(f"tool_{key}", enabled.get(key, False))
    enabled[key] = toggle_col.toggle(name, key=f"tool_{key}", label_visibility="collapsed")

    if enabled[key]:
        with st.expander(f"{name} settings"):
            if key == "web":
                config["web"]["results"] = st.slider("Number of results", 1, 10, config["web"]["results"])
                if not os.getenv("TAVILY_API_KEY"):
                    st.warning("TAVILY_API_KEY is not set.")
            elif key == "wiki":
                languages = ["en", "fr", "ar"]
                config["wiki"]["lang"] = st.selectbox(
                    "Language", languages, index=languages.index(config["wiki"]["lang"]))
            elif key == "calc":
                expression = st.text_input("Try it", placeholder="20 * 3")
                if expression:
                    try:
                        st.metric("Result", calculate(expression))
                    except (ValueError, SyntaxError, ZeroDivisionError, OverflowError, RecursionError) as e:
                        st.error(str(e))
    st.divider()