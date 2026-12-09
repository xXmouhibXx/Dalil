"""Day 2: download sources, extract text, split into chunks with metadata."""

import csv
import json
import time
from pathlib import Path

import requests
import trafilatura

SOURCES_PATH = Path("data/sources.csv")
RAW_DIR = Path("data/raw")
OUTPUT_PATH = Path("data/chunks.json")

CHUNK_SIZE = 800  # characters
OVERLAP = 100     # characters shared between consecutive chunks
HEADERS = {"User-Agent": "DalilBot/0.1 (student RAG project)"}

NOISE = [
    "Trouver plus d'actualités",
    "Faites parvenir votre voix",
    "Laissez votre avis",
    "Got Cookies?",
    "Idariyat Podcast",
]


def load_sources(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fetch(url: str, cache_path: Path, max_retries: int = 3) -> str:
    """Download a page once, then reuse the local copy. Retries on 429."""
    if cache_path.exists():
        return cache_path.read_text(encoding="utf-8")

    for attempt in range(1, max_retries + 1):
        response = requests.get(url, headers=HEADERS, timeout=20)
        if response.status_code == 429:
            wait = 30 * attempt  # 30s, then 60s, then 90s
            print(f"⏳ 429 on {url}: waiting {wait}s (attempt {attempt}/{max_retries})")
            time.sleep(wait)
            continue
        response.raise_for_status()
        cache_path.write_text(response.text, encoding="utf-8")
        time.sleep(5)  # slower pace than before
        return response.text

    raise RuntimeError(f"Still rate-limited after {max_retries} attempts: {url}")


def extract_text(html: str) -> str:
    return trafilatura.extract(html) or ""


def clean(text: str) -> str:
    kept_lines = []
    for line in text.splitlines():              # for each line in the text
        line = line.strip()                     # remove spaces around it
        if not line:                            # empty → skip
            continue
        if any(phrase in line for phrase in NOISE):  # noise → skip
            continue
        kept_lines.append(line)                 # otherwise → keep
    return "\n".join(kept_lines)                # glue back together

 


def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = OVERLAP) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start : start + size])
        start += size - overlap
    return chunks


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    all_chunks = []

    for source in load_sources(SOURCES_PATH):
        try:
            html = fetch(source["url"], RAW_DIR / f"{source['id']}.html")
        except Exception as error:
            print(f"❌ {source['id']}: {error}")
            continue

        text = clean(extract_text(html))

        if len(text) < 200:
            print(f"⚠️  {source['id']}: very little text ({len(text)} chars), check this page")

        for i, chunk in enumerate(chunk_text(text)):
            all_chunks.append({
                "id": f"{source['id']}-{i:03d}",
                "text": chunk,
                "source_id": source["id"],
                "topic": source["topic"],
                "lang": source["lang"],
                "title": source["title"],
                "url": source["url"],
            })

        print(f"✅ {source['id']}: {len(text)} chars")

    OUTPUT_PATH.write_text(
        json.dumps(all_chunks, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n💾 {len(all_chunks)} chunks saved to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()