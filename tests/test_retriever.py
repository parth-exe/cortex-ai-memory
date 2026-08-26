"""
tests/test_retriever.py
~~~~~~~~~~~~~~~~~~~~~~~
Unit tests for WeightedMemoryRetriever.

These tests mock the Neo4j driver so they run without a live database.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from cortex_memory.config import CortexConfig
from cortex_memory.retrieval.retriever import WeightedMemoryRetriever


@pytest.fixture
def config() -> CortexConfig:
    return CortexConfig(
        neo4j_uri="bolt://localhost:7687",
        neo4j_username="neo4j",
        neo4j_password="test",
        groq_api_key="test-key",
        top_k=3,
        score_threshold=0.65,
    )


@pytest.fixture
def mock_embedder():
    embedder = MagicMock()
    # SentenceTransformer.encode() returns a numpy array (which has .tolist()).
    # Mimic that by returning a MagicMock whose .tolist() gives a plain list.
    mock_array = MagicMock()
    mock_array.tolist.return_value = [0.1] * 384
    embedder.encode.return_value = mock_array
    return embedder


@patch("cortex_memory.retrieval.retriever.GraphDatabase.driver")
def test_retriever_init_creates_vector_index(mock_driver, config, mock_embedder):
    """Retriever should attempt to create the vector index on init."""
    mock_session = MagicMock()
    mock_driver.return_value.session.return_value.__enter__ = lambda s, *a: mock_session
    mock_driver.return_value.session.return_value.__exit__ = MagicMock(return_value=False)

    retriever = WeightedMemoryRetriever(config=config, embedder=mock_embedder)
    mock_session.run.assert_called_once()
    retriever.close()


@patch("cortex_memory.retrieval.retriever.GraphDatabase.driver")
def test_search_returns_filtered_memories(mock_driver, config, mock_embedder):
    """search_weighted_memories should filter memories below the threshold."""
    high_score = {
        "label": "Japan Trip",
        "content": "User loves Japan.",
        "importance": "high",
        "tags": [],
        "related_entities": ["Japan"],
        "score": 0.9,
        "importance_weight": 1.2,
        "stability_weight": 1.1,
        "tag_matches": 0,
        "weighted_score": 0.88,
    }
    low_score = {**high_score, "label": "Low Score", "weighted_score": 0.3, "score": 0.3}

    mock_session = MagicMock()
    mock_session.run.return_value = [
        MagicMock(data=lambda: high_score),
        MagicMock(data=lambda: low_score),
    ]
    mock_driver.return_value.session.return_value.__enter__ = lambda s, *a: mock_session
    mock_driver.return_value.session.return_value.__exit__ = MagicMock(return_value=False)

    retriever = WeightedMemoryRetriever(config=config, embedder=mock_embedder)
    # Reset call count after init
    mock_session.run.reset_mock()
    mock_session.run.return_value = [
        MagicMock(data=lambda: high_score),
        MagicMock(data=lambda: low_score),
    ]

    results = retriever.search_weighted_memories("Japan")
    assert len(results) == 1
    assert results[0]["label"] == "Japan Trip"
    retriever.close()


@patch("cortex_memory.retrieval.retriever.GraphDatabase.driver")
def test_reinforce_memory_calls_cypher(mock_driver, config, mock_embedder):
    """reinforce_memory should execute the reinforce Cypher with the label."""
    mock_session = MagicMock()
    mock_driver.return_value.session.return_value.__enter__ = lambda s, *a: mock_session
    mock_driver.return_value.session.return_value.__exit__ = MagicMock(return_value=False)

    retriever = WeightedMemoryRetriever(config=config, embedder=mock_embedder)
    mock_session.run.reset_mock()

    retriever.reinforce_memory("Japan Trip")
    mock_session.run.assert_called_once()
    call_kwargs = mock_session.run.call_args
    assert call_kwargs[1].get("label") == "Japan Trip"
    retriever.close()
