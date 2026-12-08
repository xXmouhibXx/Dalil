"""Day 1: ask an LLM a Tunisian admin question WITHOUT documents (no RAG)."""

import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

BASE_URL = "https://api.groq.com/openai/v1"
MODEL = "openai/gpt-oss-120b"
QUESTIONS = [
    "Quels sont les frais exacts et les documents pour un passeport tunisien en 2026 ?",
    "ما هي الوثائق المطلوبة لاستخراج بطاقة التعريف الوطنية في تونس؟",
]


def get_client() -> OpenAI:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is missing. Add it to your .env file.")
    return OpenAI(api_key=api_key, base_url=BASE_URL)


def ask(client: OpenAI, question: str) -> str:
    messages = [
        {
            "role": "system",
            "content": "You are an assistant for Tunisian administrative procedures.",
        },
        {"role": "user", "content": question},
    ]
    response = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        temperature=0.2,
    )
    return response.choices[0].message.content or ""


def main() -> None:
    client = get_client()
    for question in QUESTIONS:
        print(f"\n❓ {question}\n")
        print(ask(client, question))
        print("-" * 60)


if __name__ == "__main__":
    main()