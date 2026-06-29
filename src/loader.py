# src/loader.py
from langchain_community.document_loaders import PyPDFLoader


def load_pdf(file_path: str) -> list:
    loader = PyPDFLoader(file_path)
    documents = loader.load()
    print(f"[Loader] Loaded {len(documents)} pages from '{file_path}'")
    return documents
