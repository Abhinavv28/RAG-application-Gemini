import sys
from pathlib import Path

import pytest

# Make application imports work from the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils import split_text

def test_split_text_returns_chunks():
    text = "This is a sample document. " * 100

    chunks = split_text(text, "sample.pdf")

    assert len(chunks) > 1
    assert all("text" in chunk for chunk in chunks)
    assert all(chunk["source"] == "sample.pdf" for chunk in chunks)

def test_split_text_preserves_document_content():
    text = "Artificial intelligence is transforming technology."

    chunks = split_text(text, "test.pdf")

    assert len(chunks) == 1
    assert chunks[0]["text"] == text
    assert chunks[0]["source"] == "test.pdf"

def test_split_text_empty_input():
    chunks = split_text("", "empty.pdf")

    assert chunks == []
