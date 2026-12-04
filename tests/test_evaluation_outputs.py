import sys
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml

import generate_evals
from _core import utils


def test_evaluation_applies_provider_preprocessing_and_reports_distinct_models(
    evaluation_runtime: SimpleNamespace,
    read_evaluation_rows: Callable[[], list[dict[str, str]]],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    runtime = evaluation_runtime
    config = runtime.config
    config["embeddings"]["huggingface"] = {
        "shared": {
            "model": "example/local",
            "use_passage_prefix": True,
            "use_query_prefix": True,
            "use_query_prompt": True,
            "query_prompt_name": "web_search_query",
            "use_passage_prompt": True,
        }
    }
    config["embeddings"]["openrouter"] = {"models": {"shared": "example/remote"}}
    config["search"]["alpha"] = [1.0]
    config["model"]["max_document_tokens"] = 6

    pd.DataFrame(
        {
            "id": ["d1", "d2"],
            "title": ["title one", "title two"],
            "text": ["first! hidden", "second hidden"],
        }
    ).to_parquet(tmp_path / "corpus.parquet")
    pd.DataFrame({"id": ["q1", "q2"], "text": ["one", "two"]}).to_parquet(
        tmp_path / "queries.parquet"
    )
    pd.DataFrame({"query-id": ["q1", "q2"], "corpus-id": ["d1", "d2"]}).to_parquet(
        tmp_path / "qrels.parquet"
    )
    config_path = tmp_path / "evaluation.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    local_requests: dict[tuple[str, ...], str] = {}
    remote_requests: set[tuple[str, tuple[str, ...]]] = set()
    indexed: list[list[dict[str, str]]] = []
    current_index: dict[tuple[float, ...], str] = {}

    def encode(texts: list[str], *, prompt_name: str, **_options: Any) -> np.ndarray:
        local_requests[tuple(texts)] = prompt_name
        return np.eye(len(texts))

    def post(_url: str, *, json: dict[str, Any], **_options: Any) -> SimpleNamespace:
        texts = json["input"]
        remote_requests.add((json["model"], tuple(texts)))
        rows = [
            {"index": index, "embedding": vector}
            for index, vector in enumerate([[0.0, 2.0], [2.0, 0.0]])
        ]
        return SimpleNamespace(
            raise_for_status=lambda: None, json=lambda: {"data": rows}
        )

    def index(
        _collection: object, documents: list[dict[str, str]], vectors: np.ndarray
    ) -> None:
        indexed.append(documents)
        current_index.clear()
        current_index.update(
            (tuple(vector), document["id"])
            for document, vector in zip(documents, vectors, strict=True)
        )

    def hybrid(*, vector: list[float], **_options: Any) -> SimpleNamespace:
        doc_id = current_index[tuple(vector)]
        return SimpleNamespace(
            objects=[SimpleNamespace(properties={"document_id": doc_id})]
        )

    monkeypatch.setattr(
        sys, "argv", ["generate_evals.py", "--config", str(config_path)]
    )
    monkeypatch.setattr(generate_evals, "load_config", utils.load_config)
    monkeypatch.setattr(
        generate_evals,
        "load_mteb_retrieval_data_from_dir",
        utils.load_mteb_retrieval_data_from_dir,
    )
    monkeypatch.setattr(
        generate_evals, "get_openrouter_embeddings", utils.get_openrouter_embeddings
    )
    monkeypatch.setattr(generate_evals, "index_weaviate_documents", index)
    monkeypatch.setattr(runtime.model, "encode", encode)
    monkeypatch.setattr(runtime.collection.query, "hybrid", hybrid)
    monkeypatch.setattr(utils.requests, "post", post)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-placeholder")

    assert generate_evals.main() == 0

    assert local_requests == {
        ("passage: first!", "passage: second"): "passage",
        ("query: one", "query: two"): "web_search_query",
    }
    assert remote_requests == {
        ("example/remote", ("first!", "second")),
        ("example/remote", ("one", "two")),
    }
    expected_documents = [
        {"id": "d1", "text": "first!"},
        {"id": "d2", "text": "second"},
    ]
    assert indexed == [expected_documents, expected_documents]

    rows = read_evaluation_rows()
    assert len(rows) == 2
    assert {
        (
            row["model_short"],
            row["model"],
            float(row["mrr@1"]),
            float(row["hit_rate@5"]),
        )
        for row in rows
    } == {
        ("shared_hf", "example/local", 1.0, 1.0),
        ("shared_or", "example/remote", 1.0, 1.0),
    }
