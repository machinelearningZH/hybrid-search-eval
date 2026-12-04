from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import requests

import generate_evals
from _core import utils


def embedding_response(items: list[dict[str, Any]]) -> SimpleNamespace:
    return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"data": items})


def test_openrouter_embeddings_preserve_input_order_across_batches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    batches: list[list[str]] = []
    responses = iter(
        [
            [{"index": 1, "embedding": [2.0]}, {"index": 0, "embedding": [1.0]}],
            [{"index": 0, "embedding": [3.0]}],
        ]
    )

    def post(_url: str, *, json: dict[str, Any], **_kwargs: Any) -> SimpleNamespace:
        batches.append(json["input"])
        return embedding_response(next(responses))

    monkeypatch.setattr(utils.requests, "post", post)

    embeddings = utils.get_openrouter_embeddings(
        ["first", "second", "third"], batch_size=2, api_key="test-key"
    )

    np.testing.assert_array_equal(embeddings, [[1.0], [2.0], [3.0]])
    assert batches == [["first", "second"], ["third"]]


@pytest.mark.parametrize(
    "items",
    [
        [{"index": 0, "embedding": [1.0]}],
        [{"index": 0, "embedding": [1.0]}, {"index": 0, "embedding": [2.0]}],
        [{"index": 0, "embedding": [1.0]}, {"index": 2, "embedding": [2.0]}],
        [{"index": False, "embedding": [1.0]}, {"index": 1, "embedding": [2.0]}],
        [{"index": 0, "embedding": [1.0]}, {"index": 1, "embedding": []}],
        [{"index": 0, "embedding": [1.0]}, {"index": 1, "embedding": [float("nan")]}],
        [{"index": 0, "embedding": ["1"]}, {"index": 1, "embedding": ["2"]}],
        [{"index": 0, "embedding": [[1.0]]}, {"index": 1, "embedding": [[2.0]]}],
    ],
    ids=[
        "missing",
        "duplicate",
        "out-of-range",
        "boolean",
        "empty",
        "nan",
        "text",
        "nested",
    ],
)
def test_openrouter_rejects_malformed_embeddings(
    monkeypatch: pytest.MonkeyPatch, items: list[dict[str, Any]]
) -> None:
    response = embedding_response(items)
    monkeypatch.setattr(utils.requests, "post", lambda *_args, **_kwargs: response)

    with pytest.raises(ValueError, match="embedding"):
        utils.get_openrouter_embeddings(["first", "second"], api_key="test-key")


def test_openrouter_passes_bounded_timeouts_and_propagates_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def post(_url: str, *, timeout: tuple[float, float], **_kwargs: Any) -> None:
        assert timeout == (2.0, 7.0)
        raise requests.Timeout("read timed out")

    monkeypatch.setattr(utils.requests, "post", post)
    with pytest.raises(requests.Timeout, match="read timed out"):
        utils.get_openrouter_embeddings(
            ["text"], api_key="test-key", connect_timeout=2.0, read_timeout=7.0
        )


@pytest.mark.parametrize("timeout", [0, -1, True, "5", float("inf"), float("nan")])
def test_openrouter_rejects_invalid_timeouts_before_starting_evaluation(
    evaluation_runtime: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    timeout: object,
) -> None:
    config = evaluation_runtime.config
    config["embeddings"]["openrouter"] = {
        "models": {"remote": "test/model"},
        "settings": {"connect_timeout": timeout, "read_timeout": timeout},
    }

    def unexpected_startup(**_kwargs: Any) -> None:
        pytest.fail("invalid timeouts reached Weaviate startup")

    monkeypatch.setattr(
        generate_evals.weaviate, "connect_to_embedded", unexpected_startup
    )

    assert generate_evals.main() == 1
    errors = capsys.readouterr().out
    assert "connect_timeout" in errors
    assert "read_timeout" in errors


def test_openrouter_rejects_dimension_changes_between_batches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vectors = iter([[1.0], [1.0, 2.0]])

    def post(_url: str, **_kwargs: Any) -> SimpleNamespace:
        return embedding_response([{"index": 0, "embedding": next(vectors)}])

    monkeypatch.setattr(utils.requests, "post", post)
    with pytest.raises(ValueError, match="embedding dimension mismatch"):
        utils.get_openrouter_embeddings(
            ["first", "second"], batch_size=1, api_key="test-key"
        )


@pytest.mark.parametrize("backend", ["openrouter", "huggingface"])
@pytest.mark.parametrize(
    ("invalid_stage", "shape"),
    [("documents", (1, 3)), ("queries", (1, 3)), ("queries", (2, 2))],
    ids=["short-documents", "short-queries", "query-dimension"],
)
def test_evaluation_rejects_invalid_embeddings_without_publishing_results(
    monkeypatch: pytest.MonkeyPatch,
    evaluation_runtime: SimpleNamespace,
    read_evaluation_rows: Callable[[], list[dict[str, str]]],
    backend: str,
    invalid_stage: str,
    shape: tuple[int, int],
) -> None:
    runtime = evaluation_runtime
    config = runtime.config
    config["search"]["alpha"] = [1.0]
    if backend == "openrouter":
        del config["embeddings"]["huggingface"]
        config["embeddings"]["openrouter"] = {"models": {"remote": "test/model"}}
        monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")

    def encode(texts: list[str], **_kwargs: Any) -> np.ndarray:
        stage = "documents" if texts == ["first", "second"] else "queries"
        return np.ones(shape if stage == invalid_stage else (2, 3))

    monkeypatch.setattr(runtime.model, "encode", encode)

    assert generate_evals.main() == 0

    assert read_evaluation_rows() == []
    assert runtime.searched == []
    assert list(Path(config["embeddings"]["cache_dir"]).iterdir()) == []
    assert list(Path(config["evals"]["cache_dir"]).iterdir()) == []


def test_evaluation_applies_openrouter_timeouts_to_documents_and_queries(
    monkeypatch: pytest.MonkeyPatch,
    evaluation_runtime: SimpleNamespace,
    read_evaluation_rows: Callable[[], list[dict[str, str]]],
) -> None:
    runtime = evaluation_runtime
    config = runtime.config
    config["search"]["alpha"] = [1.0]
    del config["embeddings"]["huggingface"]
    config["embeddings"]["openrouter"] = {
        "models": {"remote": "test/model"},
        "settings": {"connect_timeout": 2.0, "read_timeout": 7.0},
    }
    requests_sent: list[list[str]] = []

    def post(
        _url: str, *, json: dict[str, Any], timeout: tuple[float, float], **_kwargs: Any
    ) -> SimpleNamespace:
        assert timeout == (2.0, 7.0)
        requests_sent.append(json["input"])
        return embedding_response(
            [{"index": 0, "embedding": [1.0]}, {"index": 1, "embedding": [2.0]}]
        )

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr(
        generate_evals, "get_openrouter_embeddings", utils.get_openrouter_embeddings
    )
    monkeypatch.setattr(utils.requests, "post", post)

    assert generate_evals.main() == 0

    assert requests_sent == [["first", "second"], ["one", "two"]]
    [row] = read_evaluation_rows()
    assert row["model_short"] == "remote"
