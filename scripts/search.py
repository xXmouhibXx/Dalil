import sys
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent
DB_DIR = ROOT / "data" / "chroma"
MODEL_NAME = "intfloat/multilingual-e5-small"


def search(question, k=3):
    model = SentenceTransformer(MODEL_NAME)
    q_vec = model.encode(["query: " + question], normalize_embeddings=True)

    collection = chromadb.PersistentClient(path=str(DB_DIR)).get_collection("dalil")
    results = collection.query(query_embeddings=q_vec.tolist(), n_results=k)

    for doc, meta, dist in zip(
        results["documents"][0], results["metadatas"][0], results["distances"][0]
    ):
        print(f"\n[{dist:.3f}] {meta['title']}\n{meta['url']}\n{doc[:200]}...")


if __name__ == "__main__":
    search(" ".join(sys.argv[1:]) or "comment renouveler le passeport")