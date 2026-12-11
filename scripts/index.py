import json
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent
CHUNKS_FILE = ROOT / "data" / "chunks.json"
DB_DIR = ROOT / "data" / "chroma"
MODEL_NAME = "intfloat/multilingual-e5-small"  # good for Arabic + French, free
COLLECTION = "dalil"


def main():
    chunks = json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))
    if not chunks:
        raise SystemExit("chunks.json is empty, run ingest.py first")
    print(f"Loaded {len(chunks)} chunks")

    model = SentenceTransformer(MODEL_NAME)
    # e5 models expect "passage: " before documents and "query: " before questions
    texts = ["passage: " + c["text"] for c in chunks]
    vectors = model.encode(
        texts, batch_size=32, show_progress_bar=True, normalize_embeddings=True
    )
    print(f"Vector size: {vectors.shape[1]}")

    client = chromadb.PersistentClient(path=str(DB_DIR))
    collection = client.get_or_create_collection(
        COLLECTION, metadata={"hnsw:space": "cosine"}
    )

    collection.upsert(
        ids=[c.get("id") or f"chunk-{i}" for i, c in enumerate(chunks)],
        embeddings=vectors.tolist(),
        documents=[c["text"] for c in chunks],
        metadatas=[{"url": c["url"], "title": c["title"]} for c in chunks],
    )
    print(f"Stored {collection.count()} chunks in Chroma ✅")


if __name__ == "__main__":
    main()