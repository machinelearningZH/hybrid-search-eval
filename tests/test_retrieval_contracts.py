from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest

import generate_evals
from _core.utils import MTEBRetrievalData


def test_text_only_search_replaces_cached_scores_from_document_id_matches(
    evaluation_runtime: SimpleNamespace,
    read_evaluation_rows: Callable[[], list[dict[str, str]]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = evaluation_runtime
    runtime.config["search"].update(
        include_bm25_baseline=True,
        alpha=[0.5],
        metrics={"mrr_k": [1], "hit_rate_k": [1]},
    )
    dataset = MTEBRetrievalData(
        pd.DataFrame({"id": ["oak", "d2"], "text": ["fern", "oak"]}),
        pd.DataFrame({"id": ["q1", "q2"], "text": ["oak", "fern"]}),
        pd.DataFrame({"query-id": ["q1", "q2"], "corpus-id": ["d2", "oak"]}),
    )
    monkeypatch.setattr(
        generate_evals, "load_mteb_retrieval_data_from_dir", lambda _path: dataset
    )
    indexed_documents: list[dict[str, str]] = []

    def index(
        _collection: object, documents: list[dict[str, str]], *_args: Any
    ) -> None:
        indexed_documents[:] = [
            {"document_id": document["id"], "text": document["text"]}
            for document in documents
        ]

    def search(
        *,
        query: str,
        limit: int,
        query_properties: list[str] | None = None,
        **_kwargs: Any,
    ) -> SimpleNamespace:
        fields = query_properties or ["document_id", "text"]
        matches = [
            SimpleNamespace(properties=document)
            for document in indexed_documents
            if any(document[field] == query for field in fields)
        ]
        return SimpleNamespace(objects=matches[:limit])

    cache_key = generate_evals.generate_eval_cache_key

    def old_cache_key(*args: Any, **kwargs: Any) -> str:
        identity = dict(kwargs["cache_identity"])
        identity.pop("query_properties", None)
        return cache_key(*args, **{**kwargs, "cache_identity": identity})

    monkeypatch.setattr(generate_evals, "index_weaviate_documents", index)
    monkeypatch.setattr(runtime.collection.query, "hybrid", search)
    with monkeypatch.context() as old:
        old.setattr(
            runtime.collection.query,
            "hybrid",
            lambda query_properties=None, **kwargs: search(**kwargs),
        )
        old.setattr(generate_evals, "generate_eval_cache_key", old_cache_key)
        assert generate_evals.main() == 0

    assert [
        (row["model_short"], row["mrr@1"], row["hit_rate@1"])
        for row in read_evaluation_rows()
    ] == [("Baseline_BM25", "0.5", "0.5"), ("mini", "0.5", "0.5")]
    cache_dir = Path(runtime.config["evals"]["cache_dir"])
    old_results = {path: path.read_bytes() for path in cache_dir.glob("*.json")}
    encoded = runtime.encoded.copy()

    assert generate_evals.main() == 0

    assert [
        (row["model_short"], row["mrr@1"], row["hit_rate@1"])
        for row in read_evaluation_rows()
    ] == [("Baseline_BM25", "1.0", "1.0"), ("mini", "1.0", "1.0")]
    assert runtime.encoded == encoded
    assert {path: path.read_bytes() for path in old_results} == old_results


def test_evaluation_scores_each_query_with_its_own_embedding(
    evaluation_runtime: SimpleNamespace,
    read_evaluation_rows: Callable[[], list[dict[str, str]]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = evaluation_runtime
    runtime.config["search"]["alpha"] = [1.0]
    indexed_vectors: dict[tuple[float, ...], str] = {}

    def encode(texts: list[str], **_kwargs: Any) -> np.ndarray:
        vectors = {
            "first": [1.0, 0.0],
            "second": [0.0, 1.0],
            "one": [1.0, 0.0],
            "two": [0.0, 1.0],
        }
        return np.array([vectors[text] for text in texts])

    def index(
        _collection: object,
        documents: list[dict[str, str]],
        embeddings: np.ndarray,
    ) -> None:
        indexed_vectors.update(
            (tuple(vector), document["id"])
            for document, vector in zip(documents, embeddings, strict=True)
        )

    def search(*, vector: list[float], **_kwargs: Any) -> SimpleNamespace:
        return SimpleNamespace(
            objects=[
                SimpleNamespace(
                    properties={"document_id": indexed_vectors[tuple(vector)]}
                )
            ]
        )

    monkeypatch.setattr(runtime.model, "encode", encode)
    monkeypatch.setattr(generate_evals, "index_weaviate_documents", index)
    monkeypatch.setattr(runtime.collection.query, "hybrid", search)

    assert generate_evals.main() == 0

    [row] = read_evaluation_rows()
    assert row["mrr@1"] == "1.0"
