"""청크를 로컬 Chroma에 적재하고 절 이름으로 범위를 좁혀 검색한다."""

from collections import Counter
from hashlib import sha256

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from prepare_documents import ROOT, load_docs

MODEL = "hotchpotch/bekko-embedding-v1-a25m"


def make_embeddings():
    return HuggingFaceEmbeddings(model_name=MODEL, model_kwargs={"device": "cpu"},
                                 encode_kwargs={"normalize_embeddings": True, "batch_size": 2})


def open_store(embeddings):
    return Chroma(collection_name="youth_welfare_bekko", embedding_function=embeddings,
                  persist_directory=str(ROOT / "chroma_db"),
                  collection_configuration={"hnsw": {"space": "cosine"}})


def index_chunks(store, chunks):
    records = {}
    for doc in chunks:
        key = f"{doc.metadata['page']}\n{doc.metadata['section']}\n{doc.page_content}"
        records[sha256(key.encode()).hexdigest()] = doc
    existing = set(store.get(include=[])["ids"])
    new_ids = sorted(records.keys() - existing)
    if new_ids:
        store.add_documents([records[key] for key in new_ids], ids=new_ids)
    stale = existing - records.keys()
    if stale:
        store.delete(ids=sorted(stale))
    return len(store.get(include=[])["ids"])


def search(store, question, section=None, k=5):
    where = {"section": section} if section else None
    hits = store.similarity_search_with_score(question, k=k, filter=where)
    return [(doc, 1.0 - distance) for doc, distance in hits]


if __name__ == "__main__":
    chunks = load_docs("chunks.json")
    store = open_store(make_embeddings())
    print("절별 청크 수", dict(Counter(d.metadata["section"] for d in chunks)))
    print("적재 후 청크 수", index_chunks(store, chunks))
    print("다시 적재한 후", index_chunks(store, chunks))

