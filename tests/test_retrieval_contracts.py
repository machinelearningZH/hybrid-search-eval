from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import generate_evals


def capture_rankings(
    monkeypatch: pytest.MonkeyPatch,
) -> list[list[str]]:
    rankings: list[list[str]] = []
    compute_metrics = generate_evals.compute_metrics

    def capture(
        results: list[tuple[list[str], list[str]]], cutoffs: dict[str, list[int]]
    ) -> dict[str, float]:
        rankings.extend(retrieved for retrieved, _relevant in results)
        return compute_metrics(results, cutoffs)

    monkeypatch.setattr(generate_evals, "compute_metrics", capture)
    return rankings


def test_all_lexical_searches_restrict_matching_to_text(
    evaluation_runtime: SimpleNamespace,
) -> None:
    runtime = evaluation_runtime
    runtime.config["search"]["include_bm25_baseline"] = True

    assert generate_evals.main() == 0
    assert runtime.searched
    assert all(call.get("query_properties") == ["text"] for call in runtime.searched)


def test_updated_retrieval_policy_recomputes_legacy_results_but_reuses_embeddings(
    evaluation_runtime: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = evaluation_runtime
    runtime.config["search"]["include_bm25_baseline"] = True
    rankings = capture_rankings(monkeypatch)
    generate_cache_key = generate_evals.generate_eval_cache_key

    def old_retrieval_key(*args: Any, **kwargs: Any) -> str:
        identity = dict(kwargs["cache_identity"])
        identity.pop("query_properties", None)
        kwargs["cache_identity"] = identity
        return generate_cache_key(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(generate_evals, "generate_eval_cache_key", old_retrieval_key)
        assert generate_evals.main() == 0
    first_encoded = len(runtime.encoded)
    first_ranked = len(rankings)
    old_results = set(Path(runtime.config["evals"]["cache_dir"]).glob("*.json"))

    assert generate_evals.main() == 0
    assert len(runtime.encoded) == first_encoded
    assert len(rankings) > first_ranked
    assert old_results <= set(Path(runtime.config["evals"]["cache_dir"]).glob("*.json"))
