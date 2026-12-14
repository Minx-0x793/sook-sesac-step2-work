"""README의 평가 문항을 검색한 결과와 실제 답을 outputs에 기록한다."""

import math
import re

from answer_welfare import answer, make_answer_chain, NO_ANSWER
from prepare_documents import ROOT, save_json
from search_welfare import make_embeddings, open_store, search


def cases():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    return re.findall(r"^\d+\. (.+?\?) 정답 (.+?), (\d+)쪽$", readme, re.M)


def evaluate_search(embeddings, store, questions):
    vector = embeddings.embed_query(questions[0][0])
    save_json("embedding.json", {"first_values": vector[:5], "dimension": len(vector),
                                 "norm": math.sqrt(sum(x * x for x in vector))})
    records = []
    for (question, _, _), section in zip(questions, ["고용지원"] * 4 + ["주거대출"], strict=True):
        record = {"question": question, "section": section}
        for label, selected in [("all", None), ("filtered", section)]:
            record[label] = [dict(metadata=d.metadata, text=d.page_content, cosine=score)
                             for d, score in search(store, question, selected)]
        records.append(record)
    save_json("retrieval.json", records)


def evaluate():
    embeddings = make_embeddings()
    store = open_store(embeddings)
    questions = cases()
    evaluate_search(embeddings, store, questions)
    chain = make_answer_chain()
    answers = []
    for question, expected, page in questions:
        reply = answer(question, store, chain)
        value_ok = expected.replace(" ", "") in reply.replace(" ", "")
        pages = re.findall(r"(\d+)쪽", reply.partition("근거 · ")[2])
        answers.append(dict(question=question, reply=reply, expected=expected, page=page,
                            passed=value_ok and pages == [page]))
        save_json("answers.json", answers)
        print(reply, flush=True)
    outside = "목성의 위성은 몇 개인가요?"
    reply = answer(outside, store, chain)
    answers.append(dict(question=outside, reply=reply, passed=reply == NO_ANSWER))
    save_json("answers.json", answers)


if __name__ == "__main__":
    evaluate()

