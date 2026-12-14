"""안내서에서 검색한 근거와 원본 쪽 번호를 보여 주는 대화 화면.

이 폴더에서 실행합니다: uv run python -m streamlit run streamlit_app.py
"""

import streamlit as st
from openai import APIError
from langchain_core.exceptions import OutputParserException

from answer_welfare import answer, make_answer_chain
from prepare_documents import load_docs
from search_welfare import index_chunks, make_embeddings, open_store


@st.cache_resource  # 앱이 켜져 있는 동안 한 번만 실행해 모델을 다시 만들지 않습니다
def load_resources():
    store = open_store(make_embeddings())
    index_chunks(store, load_docs("chunks.json"))
    return store, make_answer_chain()


def make_reply(messages):
    """지난 대화와 마지막 질문을 받아 답 글을 돌려줍니다."""
    return answer(messages[-1]["content"], *load_resources())


st.set_page_config(page_title="청년 복지 안내",   # 브라우저 탭에 보이는 제목
                   page_icon=":material/chat:")  # 브라우저 탭에 보이는 아이콘
st.title("청년 복지서비스 안내")
st.caption("보건복지부 · 한국사회보장정보원 『2026 나에게 힘이 되는 복지서비스』 청년층 20~42쪽")

if "messages" not in st.session_state:
    st.session_state.messages = []  # 대화 기록. role 은 user 또는 assistant 입니다

with st.chat_message("assistant"):  # 말풍선을 쓰는 쪽. assistant 는 답, user 는 질문입니다
    st.markdown("청년 고용, 주거 지원에 관해 궁금한 것을 입력합니다.")

for message in st.session_state.messages:  # 화면이 다시 그려질 때 지난 대화를 다시 보입니다
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("예: 청년월세 지원은 얼마까지 받을 수 있어?")  # 입력 칸에 흐리게 보이는 안내 글
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("답을 만들고 있습니다"):
            try:
                reply = make_reply(st.session_state.messages)
            except (APIError, OutputParserException):
                st.error("답변을 가져오지 못했습니다. 잠시 뒤 다시 질문해 주세요.")
                st.stop()
        st.markdown(reply)
    st.session_state.messages.append({"role": "assistant", "content": reply})
