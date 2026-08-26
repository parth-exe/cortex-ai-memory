"""
Cortex AI — Memory Module (cortex_memory.__main__)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Authors:
    1. Parth Upadhya
    2. Devansh Chamoli

CLI entrypoint — invoked via ``python -m cortex_memory`` or the
``cortex-vault`` script installed by pyproject.toml.

Usage
-----
    cortex-memory chat "What do I know about Japan?"
    cortex-memory ingest "User loves hiking in the Alps."
"""

from __future__ import annotations

import argparse
import sys

from cortex_memory import CortexMemory


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="cortex-vault",
        description="Cortex Vault CLI — interact with your Neo4j memory graph.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # --- chat ---
    chat_parser = sub.add_parser("chat", help="Query the memory agent.")
    chat_parser.add_argument("query", help="The query to send to the assistant.")
    chat_parser.add_argument(
        "--top-k", type=int, default=None, help="Number of memories to retrieve."
    )
    chat_parser.add_argument(
        "--no-ingest", action="store_true", help="Disable auto-ingestion of the query."
    )

    # --- ingest ---
    ingest_parser = sub.add_parser("ingest", help="Ingest text into memory.")
    ingest_parser.add_argument("text", help="Text to evaluate and store.")
    ingest_parser.add_argument(
        "--source", default="cli", help="Source tag for the memory (default: 'cli')."
    )

    args = parser.parse_args()

    with CortexMemory.from_env() as memory:
        if args.command == "chat":
            response = memory.chat(
                args.query,
                top_k=args.top_k,
                auto_ingest=not args.no_ingest,
            )
            print(f"\n🤖 Assistant:\n{response}\n")

        elif args.command == "ingest":
            ingested = memory.ingest(args.text, source=args.source)
            if ingested:
                print("✅ Memory ingested successfully.")
            else:
                print("❌ No ingestion was performed.")


if __name__ == "__main__":
    main()
