import weakref
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import generate_evals


@pytest.mark.parametrize("failure", [None, "documents", "queries", "retrieval"])
def test_model_references_are_released_before_clearing_cuda_memory(
    evaluation_runtime: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    failure: str | None,
) -> None:
    runtime = evaluation_runtime
    runtime.config["embeddings"]["device"] = "cuda"
    runtime.config["search"]["alpha"] = [1.0]

    class Model:
        def encode(self, texts: list[str], **_kwargs: Any) -> np.ndarray:
            stage = "documents" if texts == ["first", "second"] else "queries"
            if stage == failure:
                raise ValueError(f"failed {stage}")
            return np.ones((len(texts), 3))

    references: list[weakref.ReferenceType[Model]] = []
    cuda_cache_cleared = False

    def create_model(*_args: Any, **_kwargs: Any) -> Model:
        model = Model()
        references.append(weakref.ref(model))
        return model

    def empty_cache() -> None:
        nonlocal cuda_cache_cleared
        [reference] = references
        assert reference() is None
        cuda_cache_cleared = True

    def fail_retrieval(**_kwargs: Any) -> None:
        raise RuntimeError("retrieval failed")

    monkeypatch.setattr(generate_evals, "SentenceTransformer", create_model)
    monkeypatch.setattr(generate_evals.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        generate_evals.torch.backends.mps, "is_available", lambda: False
    )
    monkeypatch.setattr(generate_evals.torch.cuda, "empty_cache", empty_cache)
    if failure == "retrieval":
        monkeypatch.setattr(runtime.collection.query, "hybrid", fail_retrieval)
        with pytest.raises(RuntimeError, match="retrieval failed"):
            generate_evals.main()
    else:
        assert generate_evals.main() == 0

    assert cuda_cache_cleared
    assert runtime.closed == [True]


def test_failed_model_is_released_before_next_model_completes_evaluation(
    evaluation_runtime: SimpleNamespace,
    read_evaluation_rows: Callable[[], list[dict[str, str]]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = evaluation_runtime
    runtime.config["embeddings"]["huggingface"] = {
        "broken": "broken",
        "healthy": "healthy",
    }
    runtime.config["search"]["alpha"] = [0.5]

    class Model:
        def __init__(self, *, fail_document_encoding: bool) -> None:
            self.fail_document_encoding = fail_document_encoding

        def encode(self, texts: list[str], **_kwargs: Any) -> np.ndarray:
            if self.fail_document_encoding:
                raise ValueError("document encoding failed")
            return np.ones((len(texts), 3))

    references: list[weakref.ReferenceType[Model]] = []

    def create_model(model_id: str, **_kwargs: Any) -> Model:
        assert all(reference() is None for reference in references)
        model = Model(fail_document_encoding=model_id == "broken")
        references.append(weakref.ref(model))
        return model

    monkeypatch.setattr(generate_evals, "SentenceTransformer", create_model)

    assert generate_evals.main() == 0

    [row] = read_evaluation_rows()
    assert row["model_short"] == "healthy"
    assert row["mrr@1"] == "0.5"
    assert len(references) == 2
    assert all(reference() is None for reference in references)
