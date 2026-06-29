# src/embeddings.py
import os
from langchain_huggingface import HuggingFaceEmbeddings
 
 
def get_embedding_model():
    embedding_model = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )
    print("[Embeddings] Loaded all-MiniLM-L6-v2")
    return embedding_model
