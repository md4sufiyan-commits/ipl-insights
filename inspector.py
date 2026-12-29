import inspect
import streamlit as st


def render_backend_inspector(func, modules: str, owner: str, plain_explanation: str):
    with st.expander(f"Backend Code & Explanation — {func.__name__} ({owner})"):
        st.markdown(f"**Syllabus Coverage:** {modules}")
        st.markdown(f"**What to explain to sir:** {plain_explanation}")
        st.code(inspect.getsource(func), language="python")
