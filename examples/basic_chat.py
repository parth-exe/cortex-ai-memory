"""
examples/basic_chat.py
~~~~~~~~~~~~~~~~~~~~~~
Minimal example demonstrating the CortexMemory public API.

Run from the repo root after installing the package:

    pip install -e ".[dev]"
    python examples/basic_chat.py
"""

import time

from cortex_memory import CortexMemory

# ── Configuration ────────────────────────────────────────────────────────────
# Reads NEO4J_URI, NEO4J_PASSWORD, NEO4J_USERNAME, GROQ_API_KEY from .env
# ─────────────────────────────────────────────────────────────────────────────

TEST_QUERIES = [
    "Who am I?",
    "What do I enjoy doing on weekends?",
]


def main() -> None:
    with CortexMemory.from_env() as memory:
        for query in TEST_QUERIES:
            print(f"\n{'─'*60}")
            print(f"Query: {query}")
            t0 = time.perf_counter()

            # chat() handles retrieve → respond → ingest → reinforce
            response = memory.chat(query, top_k=3)

            elapsed = time.perf_counter() - t0
            print(f"\n🤖 Assistant:\n{response}")
            print(f"\n⏱  Completed in {elapsed:.2f}s")


if __name__ == "__main__":
    main()
