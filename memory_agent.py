"""
memory_agent.py
~~~~~~~~~~~~~~~
Main runnable entrypoint script using the modular Cortex Vault (`cortex_memory`) engine.

Authors:
    1. Parth Upadhya
    2. Devansh Chamoli
"""

import time
from cortex_memory import CortexMemory


def main() -> None:
    # CortexMemory.from_env() initializes Neo4j, Groq LLM, and SentenceTransformers from .env
    with CortexMemory.from_env() as memory:
        test_queries = [
            "Who am I?",
        ]

        for q in test_queries:
            t1 = time.time()
            print(f"\nQuery: {q}")

            # .chat() automatically retrieves memory context, generates response,
            # auto-ingests new information, and reinforces recalled memories.
            response = memory.chat(q, top_k=3)

            t2 = time.time()
            print(f"\n🤖 Assistant Response: {response}")
            print(f"\n⏱ Total Time Taken: {t2 - t1:.2f}s")


if __name__ == "__main__":
    main()
