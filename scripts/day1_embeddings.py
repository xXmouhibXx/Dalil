import numpy as np
from sentence_transformers import SentenceTransformer

MODEL_NAME = "intfloat/multilingual-e5-small"

SENTENCES = [
    "ما هي الوثائق المطلوبة لاستخراج جواز السفر؟",
    "Quels documents faut-il pour renouveler la carte d'identité ?",
    "How do I register a new company in Tunisia?",
    "Recette du couscous au poisson",
    "سعر الطماطم في السوق اليوم",
]
QUERY = "documents nécessaires pour un passeport"


def rank(
    model: SentenceTransformer,
    query: str,
    docs: list[str],
    use_prefix: bool,
) -> list[tuple[float, str]]:
    """Return (score, doc) pairs sorted from most to least similar to the query."""
    if use_prefix:
        query_text = f"query: {query}"
        doc_texts = [f"passage: {d}" for d in docs]
    else:
        query_text = query
        doc_texts = docs

    query_vec = model.encode(query_text, normalize_embeddings=True)  # (384,)
    doc_vecs = model.encode(doc_texts, normalize_embeddings=True)    # (n_docs, 384)

    # Vectors are normalized, so the dot product equals cosine similarity.
    scores = doc_vecs @ query_vec                                    # (n_docs,)

    pairs = zip(scores.tolist(), docs)  # original docs, without prefixes
    return sorted(pairs, key=lambda pair: pair[0], reverse=True)


def main() -> None:
    model = SentenceTransformer(MODEL_NAME)
    for use_prefix in (True, False):
        print(f"\n=== prefix={use_prefix} ===")
        for score, doc in rank(model, QUERY, SENTENCES, use_prefix):
            print(f"{score:.3f} | {doc}")


if __name__ == "__main__":
    main()