"""
Cortex AI — Memory Module (cortex-vault)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
LLM-powered long-term memory engine backed by a Neo4j knowledge graph.

Authors & Core Contributors:
    1. Parth Upadhya
    2. Devansh Chamoli

Public API::

    from cortex_memory import CortexMemory, CortexConfig

    # Quickstart — reads NEO4J_* and GROQ_API_KEY from .env
    memory = CortexMemory.from_env()
    response = memory.chat("What do I know about Japan?")
    memory.ingest("User is planning a trip to Kyoto in October.")
    memory.close()

Low-level access::

    from cortex_memory import WeightedMemoryRetriever, ingest_text_to_memory_graph
"""

from cortex_memory.agent import CortexMemory
from cortex_memory.config import CortexConfig
from cortex_memory.ingestion.ingestor import ingest_text_to_memory_graph
from cortex_memory.retrieval.retriever import WeightedMemoryRetriever

__all__ = [
    "CortexMemory",
    "CortexConfig",
    "ingest_text_to_memory_graph",
    "WeightedMemoryRetriever",
]

__version__ = "0.1.0"
__author__ = "Parth Upadhya, Devansh Chamoli"
__authors__ = ["Parth Upadhya", "Devansh Chamoli"]

