import os
import sys

from dotenv import load_dotenv
from groq import Groq

from search import retrieve

load_dotenv()

LLM_MODEL = "openai/gpt-oss-120b"  # use the same model as day1_llm.py if different
TOP_K = 4
MAX_DISTANCE = 0.14   # temporary, we calibrate it in Step 5

SYSTEM_PROMPT = """You are Dalil, an assistant for Tunisian administrative procedures.
Rules:
- Answer ONLY using the numbered sources provided. Never use outside knowledge.
- Cite the sources you used like [1] or [2].
- If the sources do not contain the answer, say clearly that you don't know
  and suggest checking idaraty.tn. Do not guess.
- Answer in the same language as the question. If the question is in Tunisian
  dialect, answer in simple Arabic.
- Be short and clear. Use a list for required documents and steps."""

NO_ANSWER = (
    "ما لقيتش معلومة كافية في المصادر متاعي على السؤال هذا. "
    "نصيحة: ثبّت في https://www.idaraty.tn"
)


def build_context(chunks):
    """Turn the chunks into numbered sources for the prompt."""
    parts = []
    for i, c in enumerate(chunks, start=1):
        parts.append(f"[{i}] {c['title']} ({c['url']})\n{c['text']}")
    return "\n\n".join(parts)


def ask(question):
    # 1. Retrieve + filter: keep only chunks that are close enough
    chunks = [c for c in retrieve(question, k=TOP_K) if c["distance"] <= MAX_DISTANCE]
    if not chunks:
        return NO_ANSWER, []

    # 2. Call Groq (defensive check, like Day 1)
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise SystemExit("GROQ_API_KEY is missing in .env")
    client = Groq(api_key=api_key)

    user_message = f"Sources:\n{build_context(chunks)}\n\nQuestion: {question}"
    response = client.chat.completions.create(
        model=LLM_MODEL,
        temperature=0.1,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
    )
    return response.choices[0].message.content, chunks


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "comment renouveler le passeport"
    answer, sources = ask(question)

    print("\n💬 ANSWER\n" + answer)
    print("\n📎 SOURCES")
    for i, c in enumerate(sources, start=1):
        print(f"[{i}] ({c['distance']:.3f}) {c['title']} — {c['url']}")
