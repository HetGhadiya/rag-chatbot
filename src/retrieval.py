# src/retrieval.py
import os
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document


def build_vectorstore(chunks: list, embedding_model, save_path: str = "vectorstore") -> FAISS:
    print(f"[FAISS] Building vector store from {len(chunks)} chunks...")
    vectorstore = FAISS.from_documents(chunks, embedding_model)
    os.makedirs(save_path, exist_ok=True)
    vectorstore.save_local(save_path)
    print(f"[FAISS] Saved to '{save_path}/'")
    return vectorstore


def load_vectorstore(save_path: str, embedding_model) -> FAISS:
    print(f"[FAISS] Loading vector store from '{save_path}/'")
    vectorstore = FAISS.load_local(
        save_path,
        embedding_model,
        allow_dangerous_deserialization=True
    )
    return vectorstore


def search_docs(vectorstore: FAISS, query: str, k: int = 3) -> list:
    docs = vectorstore.similarity_search(query, k=k)
    print(f"[FAISS] Retrieved {len(docs)} chunks")
    return docs
