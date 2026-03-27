from typing import Dict, List, Optional, Tuple

import chromadb
from sentence_transformers import SentenceTransformer
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from config import (
    CHROMA_DIR,
    EMBEDDING_MODEL_NAME,
    GENERATION_MODEL_NAME,
    MAX_CONTEXT_CHARS,
    SYSTEM_PROMPT,
    TOP_K,
)


class CitizenServiceRAG:
    def __init__(self, collection_name: str = "citizen_service_kb") -> None:
        self.client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        self.collection = self.client.get_collection(collection_name)

        self.embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)

        self.tokenizer = AutoTokenizer.from_pretrained(GENERATION_MODEL_NAME)
        self.gen_model = AutoModelForSeq2SeqLM.from_pretrained(GENERATION_MODEL_NAME)
        self.gen_model.eval()
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self.gen_model.to(self._device)

    def retrieve(self, query: str, top_k: int = TOP_K) -> List[Dict]:
        query_embedding = self.embedding_model.encode(
            [query], normalize_embeddings=True
        ).tolist()

        result = self.collection.query(
            query_embeddings=query_embedding,
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )

        docs = result.get("documents", [[]])[0]
        metas = result.get("metadatas", [[]])[0]
        distances = result.get("distances", [[]])[0]

        retrieved = []
        for d, m, dist in zip(docs, metas, distances):
            retrieved.append(
                {
                    "document": d,
                    "metadata": m,
                    "distance": dist,
                }
            )
        return retrieved

    def _format_context(self, retrieved: List[Dict]) -> str:
        context_blocks = []
        total_chars = 0

        for idx, item in enumerate(retrieved, start=1):
            q = item["metadata"].get("question", "")
            a = item["metadata"].get("answer", "")
            t = item["metadata"].get("title", "")

            block = f"[{idx}] Title: {t}\nQuestion: {q}\nAnswer: {a}"

            if total_chars + len(block) > MAX_CONTEXT_CHARS:
                break

            context_blocks.append(block)
            total_chars += len(block)

        return "\n\n".join(context_blocks)

    def generate_answer(self, user_query: str, history: Optional[List[Dict]] = None) -> Tuple[str, List[Dict]]:
        retrieved = self.retrieve(user_query)
        context = self._format_context(retrieved)

        # Build a brief conversation turn summary (last 4 turns max)
        history_text = ""
        if history:
            turns = []
            for h in history[-4:]:
                role = h.get("role", "")
                content = h.get("content", "").strip()
                if role == "user":
                    turns.append(f"Citizen: {content}")
                elif role == "assistant":
                    turns.append(f"Assistant: {content}")
            if turns:
                history_text = "Previous conversation:\n" + "\n".join(turns) + "\n\n"

        prompt = (
            f"{SYSTEM_PROMPT}\n\n"
            f"{history_text}"
            f"Context from knowledge base:\n{context}\n\n"
            f"Current question: {user_query}\n"
            "Answer (concise, factual, cite relevant details from Context):"
        )

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            max_length=1024,
            truncation=True,
        ).to(self._device)

        with torch.no_grad():
            output_ids = self.gen_model.generate(
                **inputs,
                max_new_tokens=256,
                num_beams=4,
                early_stopping=True,
            )

        answer = self.tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()
        return answer, retrieved
