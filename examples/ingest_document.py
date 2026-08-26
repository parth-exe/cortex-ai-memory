"""
examples/ingest_document.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~
Example: ingest a block of text directly (without going through chat).

    pip install -e ".[dev]"
    python examples/ingest_document.py
"""

from cortex_memory import CortexMemory

DOCUMENT = """
User is a senior software engineer who enjoys hiking and photography.
They live in Singapore and frequently travel to Japan for work.
They prefer vegan food and enjoy listening to jazz.
They are currently learning Mandarin and playing the guitar.
"""


def main() -> None:
    with CortexMemory.from_env() as memory:
        print("Ingesting document...")
        ingested = memory.ingest(DOCUMENT.strip(), source="manual_upload")
        if ingested:
            print("✅ Document successfully ingested into the memory graph.")
        else:
            print("❌ Nothing was ingested (LLM decided the content was not worthy).")


if __name__ == "__main__":
    main()
