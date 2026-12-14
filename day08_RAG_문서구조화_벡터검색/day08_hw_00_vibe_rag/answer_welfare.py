"""검색한 청크를 Solar에 전달하고, 선택된 근거의 원본 쪽 번호를 붙인다."""

from dotenv import load_dotenv
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_upstage import ChatUpstage

from search_welfare import search

NO_ANSWER = "안내서에서 이 질문에 대한 근거를 찾을 수 없습니다."


def make_answer_chain():
    load_dotenv()
    model = ChatUpstage(model="solar-mini-4-5", base_url="https://api.upstage.ai/v1",
                        temperature=0, timeout=45, max_retries=1)
    prompt = ChatPromptTemplate.from_messages([
        ("system", "청년 복지 안내서의 발췌문만 읽고 질문에 한국어 한두 문장으로 답하세요. "
         "표는 열 제목과 같은 순서의 값을 연결하세요. 조건, 기간, 단위를 확인하세요. "
         "최댓값이나 한도를 물으면 해당 숫자를 먼저 답하세요. "
         "근거에 없는 정보는 추측하지 마세요. "
         'JSON 형식 {{"answer":"답변","sources":[근거 번호]}}으로만 출력하세요. '
         "sources에는 답에 실제 사용한 발췌문 번호만 넣으세요. "
         "확인할 수 없으면 sources를 빈 배열로 반환하세요."),
        ("human", "[발췌문]\n{context}\n\n[질문]\n{question}"),
    ])
    return prompt | model | JsonOutputParser()


def answer(question, store, chain):
    hits = search(store, question)
    context = "\n\n".join(f"[근거 {i}] {doc.page_content}" for i, (doc, _) in enumerate(hits, 1))
    result = chain.invoke({"question": question, "context": context})
    sources = result.get("sources", [])
    if not isinstance(sources, list) or not sources:
        return NO_ANSWER
    valid_ids = {str(i): doc.metadata["page"] for i, (doc, _) in enumerate(hits, 1)}
    if any(str(i) not in valid_ids for i in sources):
        return NO_ANSWER
    pages = sorted({valid_ids[str(i)] for i in sources})
    return result["answer"].strip() + "\n\n근거 · " + ", ".join(f"{p}쪽" for p in pages)

