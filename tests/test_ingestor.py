"""
tests/test_ingestor.py
~~~~~~~~~~~~~~~~~~~~~~
Unit tests for the ingestion pipeline.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from cortex_memory.config import CortexConfig
from cortex_memory.ingestion.ingestor import (
    chunk_text,
    extract_query_tags,
    generate_memory_ingestion_payload,
)


# ---------------------------------------------------------------------------
# chunk_text
# ---------------------------------------------------------------------------

def test_chunk_text_splits_long_text():
    text = "word " * 100
    chunks = chunk_text(text, max_chars=50)
    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk) <= 55  # allow slight overshoot for word boundaries


def test_chunk_text_short_text_returns_single_chunk():
    text = "Short text."
    chunks = chunk_text(text, max_chars=400)
    assert chunks == ["Short text."]


def test_chunk_text_empty_returns_empty():
    assert chunk_text("", max_chars=400) == []


# ---------------------------------------------------------------------------
# extract_query_tags
# ---------------------------------------------------------------------------

def test_extract_query_tags_removes_stop_words():
    tags = extract_query_tags("What did you tell me about the Japan trip?")
    assert "what" not in tags
    assert "the" not in tags
    assert "japan" in tags
    assert "trip" in tags


def test_extract_query_tags_deduplicates():
    tags = extract_query_tags("japan japan japan")
    assert tags.count("japan") == 1


# ---------------------------------------------------------------------------
# generate_memory_ingestion_payload
# ---------------------------------------------------------------------------

def test_generate_payload_returns_none_on_no_ingestion():
    mock_llm = MagicMock()
    mock_llm.invoke.return_value.content = "NO_INGESTION_NEEDED"
    result = generate_memory_ingestion_payload("What is the weather?", mock_llm, [])
    assert result is None


def test_generate_payload_returns_dict_on_valid_response():
    mock_llm = MagicMock()
    mock_llm.invoke.return_value.content = (
        '{"type": "event", "label": "Japan Trip", "content": "User plans Japan trip.", '
        '"related_entities": ["Japan"], "importance": "high", "stability": "stable"}'
    )
    result = generate_memory_ingestion_payload(
        "I am planning a trip to Japan next month.", mock_llm, []
    )
    assert result is not None
    assert result["label"] == "Japan Trip"
    assert result["importance"] == "high"
