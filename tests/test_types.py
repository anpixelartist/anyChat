import json
from datetime import date

import pytest
from pydantic import ValidationError

from rag.types import Answer, ChatResult, Chunk, Citation, Paper

LOCK_LINE = json.dumps(
    {
        "id": "2610.01234v1",
        "title": "A Paper",
        "authors": ["A. Author", "B. Author"],
        "submitted": "2026-10-01",
        "categories": ["cs.CL", "cs.IR"],
        "abstract": "We study retrieval.",
        "sha256": "a" * 64,
    }
)


def test_paper_builds_from_a_lock_line_alone():
    paper = Paper.model_validate_json(LOCK_LINE)
    assert paper.submitted == date(2026, 10, 1)
    assert paper.pdf_path is None


@pytest.mark.parametrize("bad_id", ["2610.01234", "2610.1234v1x", "cs/0101001v1"])
def test_paper_id_must_be_versioned_new_style(bad_id):
    data = json.loads(LOCK_LINE) | {"id": bad_id}
    with pytest.raises(ValidationError, match="id"):
        Paper.model_validate(data)


def test_paper_rejects_bad_sha_and_unknown_keys():
    with pytest.raises(ValidationError, match="sha256"):
        Paper.model_validate(json.loads(LOCK_LINE) | {"sha256": "XYZ"})
    with pytest.raises(ValidationError, match="titel"):
        Paper.model_validate(json.loads(LOCK_LINE) | {"titel": "typo"})


def test_chat_result_rejects_negative_counts():
    assert ChatResult(text="x", prompt_tokens=1, completion_tokens=1, latency_ms=5).text == "x"
    with pytest.raises(ValidationError):
        ChatResult(text="x", prompt_tokens=-1, completion_tokens=1, latency_ms=5)


def _chunk(**overrides):
    base = {
        "id": "0123456789abcdef",
        "paper_id": "2610.01234v1",
        "text": "t",
        "char_start": 0,
        "char_end": 10,
        "page_start": 1,
        "page_end": 1,
        "n_tokens": 3,
    }
    return Chunk(**(base | overrides))


def test_chunk_ranges_must_be_ordered():
    assert _chunk().char_end == 10
    with pytest.raises(ValidationError, match="char_end"):
        _chunk(char_end=0)
    with pytest.raises(ValidationError, match="page_end"):
        _chunk(page_start=3, page_end=2)


def test_citations_are_hashable_and_answer_lists_not_shared():
    assert {Citation(paper_id="2610.01234v1", page=3)} == {
        Citation(paper_id="2610.01234v1", page=3)
    }
    fields = {
        "question": "q",
        "text": "a",
        "refused": False,
        "latency_ms": 1,
        "prompt_tokens": 1,
        "completion_tokens": 1,
        "config_hash": "h",
    }
    a, b = Answer(**fields), Answer(**fields)
    a.citations.append(Citation(paper_id="2610.01234v1", page=1))
    assert b.citations == []
