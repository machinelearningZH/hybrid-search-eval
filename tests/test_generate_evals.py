import importlib
import re
import signal
import sys
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest

import generate_evals
from _core.utils import MTEBRetrievalData
from generate_evals import WeaviateRunResources, index_weaviate_documents


@pytest.mark.parametrize(
    ("search_config", "expected_metrics"),
    [
        pytest.param(
            {"metrics": {"mrr_k": [1, 2], "hit_rate_k": [1, 3]}},
            {"mrr@1": 0.2, "mrr@2": 0.3, "hit_rate@1": 0.2, "hit_rate@3": 0.6},
            id="independent-cutoffs",
        ),
        pytest.param(
            {"top_k": [1, 3]},
            {"mrr@1": 0.2, "mrr@3": 11 / 30, "hit_rate@1": 0.2, "hit_rate@3": 0.6},
            id="legacy-shared-cutoffs",
        ),
    ],
)
def test_evaluation_reports_metrics_at_configured_cutoffs(
    evaluation_runtime: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    read_evaluation_rows: Callable[[], list[dict[str, str]]],
    search_config: dict[str, Any],
    expected_metrics: dict[str, float],
) -> None:
    runtime = evaluation_runtime
    runtime.config["search"] = {
        "alpha": [0.5],
        "include_bm25_baseline": True,
        **search_config,
    }
    rankings = {
        "two matches": ["d2", "d1", "d3"],
        "third match": ["d1", "d3", "d2"],
        "no results": [],
        "first match": ["d3"],
        "irrelevant result": ["d1"],
    }
    dataset = MTEBRetrievalData(
        pd.DataFrame({"id": ["d1", "d2", "d3"], "text": ["first", "second", "third"]}),
        pd.DataFrame({"id": list(rankings), "text": list(rankings)}),
        pd.DataFrame(
            [
                ("two matches", "d1"),
                ("two matches", "d3"),
                ("third match", "d2"),
                ("no results", "d3"),
                ("first match", "d3"),
                ("irrelevant result", "d3"),
            ],
            columns=["query-id", "corpus-id"],
        ),
    )

    def search(*, query: str, limit: int, **_kwargs: Any) -> SimpleNamespace:
        return SimpleNamespace(
            objects=[
                SimpleNamespace(properties={"document_id": doc_id})
                for doc_id in rankings[query][:limit]
            ]
        )

    monkeypatch.setattr(runtime.collection.query, "hybrid", search)
    monkeypatch.setattr(
        generate_evals, "load_mteb_retrieval_data_from_dir", lambda _path: dataset
    )

    assert generate_evals.main() == 0
    rows = read_evaluation_rows()

    assert len(rows) == 2
    assert {(row["model_short"], float(row["alpha"])) for row in rows} == {
        ("Baseline_BM25", 0.0),
        ("mini", 0.5),
    }
    for row in rows:
        assert int(row["num_queries"]) == 5
        assert {
            column: float(value)
            for column, value in row.items()
            if column.startswith(("mrr@", "hit_rate@"))
        } == pytest.approx(expected_metrics)


class FakeCollections:
    def __init__(self, existing: set[str] | None = None) -> None:
        self.names = set(existing or ())

    def exists(self, name: str) -> bool:
        return name in self.names

    def create(self, name: str, **_kwargs: Any) -> SimpleNamespace:
        self.names.add(name)
        return SimpleNamespace(name=name)

    def delete(self, name: str) -> None:
        self.names.remove(name)


class FakeClient:
    def __init__(self, existing: set[str] | None = None) -> None:
        self.collections = FakeCollections(existing)
        self.close_count = 0

    def close(self) -> None:
        self.close_count += 1


def test_weaviate_collection_names_are_valid_unique_and_collision_safe() -> None:
    client = FakeClient({"Documents"})
    label = "model/org name"
    first = WeaviateRunResources(client, run_id="run-1")
    first_name = first.create_collection(label).name
    second_name = first.create_collection(label).name
    other_run = WeaviateRunResources(client, run_id="run-2")
    other_run_name = other_run.create_collection(label).name

    created_names = {first_name, second_name, other_run_name}
    assert len(created_names) == 3
    assert all(re.fullmatch(r"[A-Z][A-Za-z0-9_]*", name) for name in created_names)

    colliding = WeaviateRunResources(client, run_id="run-1")
    with pytest.raises(RuntimeError, match="collision"):
        colliding.create_collection(label)
    assert client.collections.names == {"Documents", *created_names}


def test_weaviate_cleanup_deletes_only_owned_collections_and_closes_client() -> None:
    client = FakeClient({"Documents", "unrelated"})
    resources = WeaviateRunResources(client, run_id="owned")
    indexed = resources.create_collection("BM25")
    remaining = resources.create_collection("vectors")

    with pytest.raises(ValueError, match="unowned"):
        resources.delete_collection("Documents")

    resources.delete_collection(indexed)
    assert client.collections.names == {"Documents", "unrelated", remaining.name}
    resources.cleanup()

    assert client.collections.names == {"Documents", "unrelated"}
    assert client.close_count == 1


def test_weaviate_cleanup_continues_after_deletion_failure_and_is_idempotent(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    client = FakeClient({"unrelated"})
    resources = WeaviateRunResources(client, run_id="cleanup")
    failed_name = resources.create_collection("a").name
    other_name = resources.create_collection("b").name
    attempts: list[str] = []
    delete = client.collections.delete

    def fail_one_deletion(name: str) -> None:
        attempts.append(name)
        if name == failed_name:
            raise OSError("server unavailable")
        delete(name)

    monkeypatch.setattr(client.collections, "delete", fail_one_deletion)

    resources.cleanup()
    resources.cleanup()

    assert len(attempts) == 2
    assert set(attempts) == {failed_name, other_name}
    assert client.collections.names == {"unrelated", failed_name}
    assert client.close_count == 1
    assert "server unavailable" in capsys.readouterr().out


class FakeBatch:
    def __init__(self, number_errors: int) -> None:
        self.number_errors = number_errors
        self.added: list[dict[str, Any]] = []

    def add_object(self, **kwargs: Any) -> None:
        self.added.append(kwargs)


class FakeCollection:
    def __init__(self, number_errors: int = 0, indexed_count: int = 1) -> None:
        self.dynamic_batch = FakeBatch(number_errors)
        self.batch = SimpleNamespace(
            dynamic=lambda: nullcontext(self.dynamic_batch),
            failed_objects=["failed"] if number_errors else [],
        )
        self.aggregate = SimpleNamespace(
            over_all=lambda *, total_count: SimpleNamespace(
                total_count=indexed_count if total_count else None
            )
        )


@pytest.mark.parametrize("with_vectors", [False, True], ids=["lexical", "vector"])
def test_index_weaviate_documents_preserves_text_ids_and_vector_alignment(
    with_vectors: bool,
) -> None:
    collection = FakeCollection(indexed_count=2)
    documents = [
        {"id": "d2", "text": "first passage"},
        {"id": "d1", "text": "second passage"},
    ]
    embeddings = np.array([[0.0, 1.0], [1.0, 0.0]]) if with_vectors else None

    index_weaviate_documents(collection, documents, embeddings)

    assert len(collection.dynamic_batch.added) == 2
    indexed = {
        obj["properties"]["document_id"]: obj for obj in collection.dynamic_batch.added
    }
    assert indexed["d2"]["properties"]["text"] == "first passage"
    assert indexed["d1"]["properties"]["text"] == "second passage"
    if with_vectors:
        assert indexed["d2"]["vector"] == [0.0, 1.0]
        assert indexed["d1"]["vector"] == [1.0, 0.0]
    else:
        assert all("vector" not in obj for obj in indexed.values())


def test_index_weaviate_documents_rejects_vector_count_before_import() -> None:
    collection = FakeCollection()

    with pytest.raises(ValueError, match="embedding count mismatch.*expected 1.*got 0"):
        index_weaviate_documents(
            collection, [{"id": "d1", "text": "document"}], embeddings=[]
        )

    assert collection.dynamic_batch.added == []


def test_index_weaviate_documents_rejects_batch_failures() -> None:
    collection = FakeCollection(number_errors=1)

    with pytest.raises(RuntimeError, match="batch import failed.*1"):
        index_weaviate_documents(collection, [{"id": "d1", "text": "document"}])


def test_index_weaviate_documents_verifies_indexed_count() -> None:
    collection = FakeCollection(indexed_count=0)

    with pytest.raises(RuntimeError, match="object count mismatch.*expected 1.*got 0"):
        index_weaviate_documents(collection, [{"id": "d1", "text": "document"}])


def test_signal_handler_cleans_owned_resources(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = FakeClient({"Documents"})
    resources = WeaviateRunResources(client, run_id="signal")
    resources.create_collection("model")
    monkeypatch.setattr(generate_evals, "_weaviate_resources", resources)

    with pytest.raises(SystemExit) as exited:
        generate_evals.signal_handler(signal.SIGTERM, None)

    assert exited.value.code == 1
    assert client.collections.names == {"Documents"}
    assert client.close_count == 1


def test_evaluation_module_can_be_imported_from_a_worker_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delitem(sys.modules, "generate_evals")

    with ThreadPoolExecutor(max_workers=1) as executor:
        module = executor.submit(importlib.import_module, "generate_evals").result()

    assert callable(module.main)
