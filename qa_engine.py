from typing import List, Dict
from openai import OpenAI
from vector_store import VectorStore

class QAEngine:
    def __init__(self, vector_store: VectorStore, config: Dict):
        self.vector_store = vector_store
        self.client = OpenAI()
        self.model = config.get("llm_model", "gpt-o4-mini")
        self.temperature = config.get("temperature", 0.1)
        self.top_k = config.get("top_k", 4)

    def answer_question(self, question: str, chat_history: List[Dict] = None) -> Dict[str, any]:
        relevant_docs = self.vectore_store.similarity_search(question, k=self.top_k)
        context = self._build_context(relevant_docs)
        prompt = self._build_prompt(question, context, chat_history)

        response = self.client.chat.completions.create(
            model=self.model,
            messages=prompt,
            temperature=self.temperature,
            max_tokens=100
        )

        answer = response.choices[0].message.content
        sources = self._prepare_sources(relevant_docs)

        return {
            "answer": answer,
            "sources": sources,
            "model": self.model
        }
    
    def _build_context(self, documents: List[Dict]) -> str:
        context_parts = []
        for i, doc in enumerate(documents, 1):
            context_parts.append(f"[Source {i}: {doc["source"]}]\n{doc["text"]}\n")
        return "\n".join(context_parts)
    
    def _build_prompt(self, question: str, context: str, chat_history: List[Dict] = None) -> List[Dict]:
        system_message = """You are a helpful AI assistant that answers questions based on the provided context from documents.

        Instructions:
        - Answer questions accurately based ONLY on the information in the provided context
        - If the context doesn't contain enough information to answer the question, say so clearly
        - Cite specific sources when making claims (e.g., "According to [Source 1]...")
        - Be concise but thorough
        - If asked about something not in the context, acknowledge this limitation
        - Maintain conversation continuity by referencing previous exchanges when relevant"""

        messages = [{"role": "system", "content": system_message}]

        if chat_history:
            recent_history = chat_history[-8:]
            for msg in recent_history:
                if msg["role"] in ["user", "assistant"]:
                    messages.append({"role": msg["role"], "content": msg["content"]})
        
        user_message = f"""Context from documents:
        {context}
        
        Question: {question}
        
        Please answer the question based on the context above."""

        messages.append({"role": "user", "content": user_message})
        return messages
    
    def _prepare_sources(self, documents: List[Dict]) -> List[Dict]:
        sources = []
        for doc in documents:
            sources.append({
                "source": doc["source"],
                "content": doc["content"],
                "chunk_id": doc.get("chunk_id", "N/A"),
                "score": doc.get("score", 0)
            })
        return sources