"""Validate OCC output before displaying its answer and citations."""

import json

import pytest

from mmar_retriever.occ import parse_answer


def response(**updates: object) -> str:
    return json.dumps(
        {
            "status": "ANSWERABLE",
            "answer": "1994",
            "full_answer": "The archive opened in 1994.",
            "sources": [2],
            **updates,
        }
    )


def test_answer_and_one_based_sources() -> None:
    answer = parse_answer("<think>reasoning</think>" + response(sources=[2, 2, 1]), 2)
    assert answer["sources"] == [2, 1]
    assert answer["full_answer"] == "The archive opened in 1994."


def test_unanswerable_without_sources() -> None:
    answer = parse_answer(
        response(
            status="UNANSWERABLE",
            answer="",
            full_answer="Not stated in the documents.",
            sources=[],
        ),
        2,
    )
    assert answer["status"] == "UNANSWERABLE"


@pytest.mark.parametrize("sources", [[0], [3], [-1], [True], [1.0], ["1"], [], None])
def test_invalid_citations(sources: object) -> None:
    with pytest.raises(ValueError):
        parse_answer(response(sources=sources), 2)


@pytest.mark.parametrize(
    "completion",
    [
        '{"answer":',
        "[]",
        response(status="unknown"),
        response(full_answer=123),
        response(answer=" "),
    ],
)
def test_invalid_response_is_not_unanswerable(completion: str) -> None:
    with pytest.raises(ValueError):
        parse_answer(completion, 2)


def test_missing_full_answer_does_not_invent_an_explanation() -> None:
    payload = {"status": "ANSWERABLE", "answer": "1994", "sources": [1]}
    answer = parse_answer(json.dumps(payload), 1)
    assert answer["answer"] == "1994"
    assert answer["full_answer"] == ""
    assert (
        parse_answer(json.dumps({**payload, "full_answer": None}), 1)["full_answer"]
        == ""
    )
