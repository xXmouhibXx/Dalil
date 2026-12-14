import sys
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent
DB_DIR = ROOT / "data" / "chroma"
MODEL_NAME = "intfloat/multilingual-e5-small"


def retrieve(question, k=3):
    """Return the k closest chunks as a list of dicts."""
    model = SentenceTransformer(MODEL_NAME)
    q_vec = model.encode(["query: " + question], normalize_embeddings=True)

    collection = chromadb.PersistentClient(path=str(DB_DIR)).get_collection("dalil")
    results = collection.query(query_embeddings=q_vec.tolist(), n_results=k)

    return [
        {"text": doc, "title": meta["title"], "url": meta["url"], "distance": dist}
        for doc, meta, dist in zip(
            results["documents"][0], results["metadatas"][0], results["distances"][0]
        )
    ]


def search(question, k=3):
    """Print the results (for testing in the terminal)."""
    for c in retrieve(question, k):
        print(f"\n[{c['distance']:.3f}] {c['title']}\n{c['url']}\n{c['text'][:200]}...")


if __name__ == "__main__":
    search(" ".join(sys.argv[1:]) or "comment renouveler le passeport")