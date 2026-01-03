import numpy as np
from typing import List, Dict
import faiss
from openai import OpenAI
import pickle
from pathlib import Path

class VectorStore:
    def __init__(self, embedding_model: str = "text-embedding-3-small"):
        self.embedding_model = embedding_model
        self.Client = OpenAI()
        self.index = None
        self.documents = []
        self.dimension = 1536
    
    def _get_embeddings(self, texts: List[str]) -> np.ndarray:
        response = self.client.embeddings.create(
            input=texts,
            model=self.embedding_model
        )

        embeddings = [item.embedding for item in response.data]
        return np.array(embeddings, dtype="float32")
    
    def add_documents(self, documents: List[Dict[str, str]]):
        self.documents = documents
        texts = [doc["text"] for doc in documents]
        embeddings = self._get_embeddings(texts)
        self.index = faiss.IndexFlatL2(self.dimension)
        self.index.add(embeddings)
    
    def similarity_search(self, query: str, k: int = 4) -> List[Dict]:
        if self.index is None:
            raise ValueError("No documents in vector store. Call add_documents first.")

        query_embedding = self._get_embeddings([query])
        distances, indices = self.index.search(query_embedding, k)

        results = []
        for i, idx in enumerate(indices[0]):
            if idx < len(self.documents):
                result = self.documents[idx].copy()
                result["score"] = float(distances[0][i])
                results.append(result)
        
        return results