import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import chromadb
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from config import CHROMA_DIR, DEV_PATH, EMBEDDING_MODEL_NAME, TRAIN_PATH


def load_squad_records(file_path: Path) -> List[Tuple[str, Dict[str, str]]]:
    """Load SQuAD-style data and return text chunks with metadata."""
    with file_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    records: List[Tuple[str, Dict[str, str]]] = []
    for article in data.get("data", []):
        title = article.get("title", "untitled")
        for paragraph in article.get("paragraphs", []):
            context = paragraph.get("context", "").strip()
            for qa in paragraph.get("qas", []):
                if qa.get("is_impossible", False):
                    continue

                answers = qa.get("answers", [])
                if not answers:
                    continue

                question = qa.get("question", "").strip()
                answer_text = answers[0].get("text", "").strip()
                if not question or not answer_text:
                    continue

                qa_id = qa.get("id", "")
                doc_text = (
                    f"Title: {title}\n"
                    f"Question: {question}\n"
                    f"Answer: {answer_text}\n"
                    f"Context: {context}"
                )
                metadata = {
                    "title": title,
                    "question": question,
                    "answer": answer_text,
                    "source": file_path.name,
                    "qa_id": qa_id,
                }
                records.append((doc_text, metadata))

    return records


def chunked(items: List, size: int):
    for i in range(0, len(items), size):
        yield items[i : i + size]


def build_collection(collection_name: str = "citizen_service_kb", reset: bool = False) -> None:
    all_records: List[Tuple[str, Dict[str, str]]] = []
    for fp in [TRAIN_PATH, DEV_PATH]:
        if fp.exists():
            all_records.extend(load_squad_records(fp))
        else:
            print(f"Skipping missing dataset: {fp}")

    if not all_records:
        raise RuntimeError("No valid records found. Check dataset paths and format.")

    print(f"Loaded {len(all_records)} QA records.")

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))

    if reset:
        try:
            client.delete_collection(collection_name)
            print(f"Deleted existing collection: {collection_name}")
        except Exception:
            pass

    collection = client.get_or_create_collection(name=collection_name)

    embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)

    ids = []
    docs = []
    metas = []

    for idx, (doc, meta) in enumerate(all_records):
        ids.append(f"doc_{idx}")
        docs.append(doc)
        metas.append(meta)

    batch_size = 256
    for batch_start, id_batch in enumerate(chunked(ids, batch_size)):
        start = batch_start * batch_size
        end = start + len(id_batch)
        doc_batch = docs[start:end]
        meta_batch = metas[start:end]

        embeddings = embedding_model.encode(doc_batch, normalize_embeddings=True).tolist()
        collection.add(
            ids=id_batch,
            documents=doc_batch,
            metadatas=meta_batch,
            embeddings=embeddings,
        )

        if (batch_start + 1) % 10 == 0:
            print(f"Indexed {end}/{len(ids)} records...")

    print(
        f"Knowledge base built in {CHROMA_DIR} with collection '{collection_name}' and {len(ids)} documents."
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build ChromaDB knowledge base from SQuAD data")
    parser.add_argument("--collection", default="citizen_service_kb", help="Collection name")
    parser.add_argument("--reset", action="store_true", help="Delete existing collection before indexing")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    build_collection(collection_name=args.collection, reset=args.reset)
