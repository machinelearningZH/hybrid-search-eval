import json
import sys
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import generate_evals
from _core import utils


def test_embedding_cache_rejects_object_arrays_without_pickle(tmp_path: Path) -> None:
    # Keep valid metadata to isolate the refusal to load a serialized object array.
    vectors = utils.save_embeddings(np.ones((1, 1)), "unsafe", tmp_path)
    np.save(vectors, np.array([["benign"]], dtype=object))

    with pytest.raises(ValueError, match="Object arrays"):
        utils.load_embeddings("unsafe", tmp_path)


def test_embedding_cache_rejects_wrong_count_and_metadata(tmp_path: Path) -> None:
    utils.save_embeddings(np.ones((1, 3)), "cache", tmp_path, {"num_documents": 1})

    utils.load_embeddings(
        "cache", tmp_path, expected_count=1, expected_metadata={"num_documents": 1}
    )
    with pytest.raises(ValueError, match="embedding count mismatch"):
        utils.load_embeddings("cache", tmp_path, expected_count=2)
    with pytest.raises(ValueError, match="Cache metadata does not match"):
        utils.load_embeddings("cache", tmp_path, expected_metadata={"num_documents": 2})


def test_eval_cache_rejects_renamed_and_legacy_payloads(tmp_path: Path) -> None:
    result = {"num_documents": 2, "num_queries": 2, "mrr@1": 1.0}
    original = utils.save_eval_results(result, "original", tmp_path)
    (tmp_path / "renamed.json").write_bytes(original.read_bytes())
    (tmp_path / "legacy.json").write_text(json.dumps(result), encoding="utf-8")

    assert utils.load_eval_results("renamed", tmp_path) is None
    assert utils.load_eval_results("legacy", tmp_path) is None
    assert utils.load_eval_results("missing", tmp_path) is None
    assert (
        utils.load_eval_results(
            "original", tmp_path, expected_metadata={"num_queries": 3}
        )
        is None
    )


def test_warm_evaluation_reuses_published_scores_without_loading_or_indexing(
    evaluation_runtime: SimpleNamespace,
    read_evaluation_rows: Callable[[], list[dict[str, str]]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = evaluation_runtime
    runtime.config["search"]["include_bm25_baseline"] = True

    assert generate_evals.main() == 0
    original = read_evaluation_rows()
    assert len(original) == 4
    for report in Path(runtime.config["output"]["results_dir"]).glob("results_*.csv"):
        report.unlink()

    def unexpected_backend_work(*_args: Any, **_kwargs: Any) -> None:
        pytest.fail("cached evaluation reached model loading, indexing or search")

    monkeypatch.setattr(generate_evals, "SentenceTransformer", unexpected_backend_work)
    monkeypatch.setattr(
        generate_evals, "index_weaviate_documents", unexpected_backend_work
    )
    monkeypatch.setattr(runtime.collection.query, "hybrid", unexpected_backend_work)

    assert generate_evals.main() == 0

    assert read_evaluation_rows() == original


@pytest.mark.parametrize(
    "array", [np.ones(3), np.array([[np.nan]]), np.array([["text"]])]
)
def test_embedding_cache_rejects_invalid_vectors(
    tmp_path: Path, array: np.ndarray
) -> None:
    vectors = utils.save_embeddings(np.ones((1, 1)), "invalid", tmp_path)
    np.save(vectors, array)

    with pytest.raises(ValueError, match="embedding"):
        utils.load_embeddings("invalid", tmp_path)


@pytest.mark.parametrize(
    ("change", "new_batches"),
    [
        ("corpus_text", [["replacement document", "second"]]),
        ("corpus_order", [["second", "first"]]),
        ("query_text", [["replacement query", "two"]]),
        ("query_order", [["two", "one"]]),
        ("qrels", []),
        ("tokens", [["fir", "sec"]]),
        ("query_prefix", [["query: one", "query: two"]]),
        ("passage_prefix", [["passage: first", "passage: second"]]),
        ("backend", [["first", "second"], ["one", "two"]]),
    ],
)
def test_changed_inputs_invalidate_only_affected_embeddings_and_scores(
    evaluation_runtime: SimpleNamespace,
    read_evaluation_rows: Callable[[], list[dict[str, str]]],
    monkeypatch: pytest.MonkeyPatch,
    change: str,
    new_batches: list[list[str]],
) -> None:
    runtime = evaluation_runtime
    runtime.config["search"]["alpha"] = [0.5]

    assert generate_evals.main() == 0
    assert runtime.encoded == [["first", "second"], ["one", "two"]]
    [original] = read_evaluation_rows()
    assert original["mrr@1"] == "0.5"
    runtime.encoded.clear()
    runtime.searched.clear()

    data = runtime.dataset
    if change == "corpus_text":
        data.corpus.loc[0, "text"] = "replacement document"
    elif change == "corpus_order":
        data.corpus = data.corpus.iloc[::-1]
    elif change == "query_text":
        data.queries.loc[0, "text"] = "replacement query"
    elif change == "query_order":
        data.queries = data.queries.iloc[::-1]
    elif change == "qrels":
        data.qrels.loc[0, "corpus-id"] = "d2"
    elif change == "tokens":
        runtime.config["model"]["max_document_tokens"] = 3
    elif change in {"query_prefix", "passage_prefix"}:
        models = runtime.config["embeddings"]["huggingface"]
        models["mini"] = {"model": models["mini"], f"use_{change}": True}
    else:
        models = runtime.config["embeddings"].pop("huggingface")
        runtime.config["embeddings"]["openrouter"] = {"models": models}
    changed_data = utils.MTEBRetrievalData(data.corpus, data.queries, data.qrels)
    monkeypatch.setattr(
        generate_evals, "load_mteb_retrieval_data_from_dir", lambda _path: changed_data
    )

    assert generate_evals.main() == 0

    assert runtime.encoded == new_batches
    assert [call["query"] for call in runtime.searched] == list(
        changed_data.queries["text"]
    )
    [changed] = read_evaluation_rows()
    assert changed["mrr@1"] == ("0.0" if change == "qrels" else "0.5")


def test_reordered_judgments_reuse_existing_scores(
    evaluation_runtime: SimpleNamespace,
    read_evaluation_rows: Callable[[], list[dict[str, str]]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = evaluation_runtime
    assert generate_evals.main() == 0
    original = read_evaluation_rows()
    runtime.encoded.clear()
    runtime.searched.clear()

    data = runtime.dataset
    reordered = utils.MTEBRetrievalData(
        data.corpus, data.queries, data.qrels.iloc[::-1]
    )
    monkeypatch.setattr(
        generate_evals, "load_mteb_retrieval_data_from_dir", lambda _path: reordered
    )

    assert generate_evals.main() == 0

    assert read_evaluation_rows() == original
    assert runtime.encoded == []
    assert runtime.searched == []


def test_changed_metric_cutoffs_update_report_even_at_same_search_depth(
    evaluation_runtime: SimpleNamespace,
    read_evaluation_rows: Callable[[], list[dict[str, str]]],
) -> None:
    runtime = evaluation_runtime
    runtime.config["search"].update(
        alpha=[0.5], metrics={"mrr_k": [10], "hit_rate_k": [5]}
    )
    assert generate_evals.main() == 0
    [original] = read_evaluation_rows()
    assert "mrr@1" not in original
    runtime.encoded.clear()

    runtime.config["search"]["metrics"]["mrr_k"] = [1, 10]
    assert generate_evals.main() == 0

    [updated] = read_evaluation_rows()
    assert updated["mrr@1"] == "0.5"
    assert updated["mrr@10"] == original["mrr@10"]
    assert runtime.encoded == []
    runtime.searched.clear()

    runtime.config["search"]["metrics"]["mrr_k"] = [10, 1]
    assert generate_evals.main() == 0

    assert read_evaluation_rows() == [updated]
    assert runtime.encoded == []
    assert runtime.searched == []


def test_force_recompute_refreshes_embeddings_and_scores(
    evaluation_runtime: SimpleNamespace,
    read_evaluation_rows: Callable[[], list[dict[str, str]]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = evaluation_runtime
    runtime.config["search"]["alpha"] = [0.5]
    assert generate_evals.main() == 0
    [original] = read_evaluation_rows()
    assert original["mrr@1"] == "0.5"
    runtime.encoded.clear()

    monkeypatch.setattr(sys, "argv", ["generate_evals.py", "--force-recompute"])
    monkeypatch.setattr(
        runtime.collection.query,
        "hybrid",
        lambda **_kwargs: SimpleNamespace(objects=[]),
    )
    assert generate_evals.main() == 0

    assert runtime.encoded == [["first", "second"], ["one", "two"]]
    [updated] = read_evaluation_rows()
    assert updated["mrr@1"] == "0.0"


@pytest.mark.parametrize(
    "invalid", [np.ones((1, 3)), np.ones((2, 2))], ids=["count", "dimension"]
)
def test_evaluation_recomputes_incompatible_cached_query_embeddings(
    evaluation_runtime: SimpleNamespace, invalid: np.ndarray
) -> None:
    runtime = evaluation_runtime
    runtime.config["search"]["alpha"] = [1.0]
    assert generate_evals.main() == 0
    runtime.encoded.clear()

    cache_dir = Path(runtime.config["embeddings"]["cache_dir"])
    query_path = next(cache_dir.glob("*queries*.npy"))
    np.save(query_path, invalid)

    assert generate_evals.main() == 0

    assert runtime.encoded == [["one", "two"]]
    restored, _metadata = utils.load_embeddings(query_path.stem, cache_dir)
    np.testing.assert_array_equal(restored, np.ones((2, 3)))
