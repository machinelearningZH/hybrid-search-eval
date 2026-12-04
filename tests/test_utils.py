from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
from matplotlib.collections import PathCollection

from _core import utils
from _core.utils import (
    MTEBRetrievalData,
    calculate_pareto_flags,
    create_tradeoff_visualization,
    load_embeddings,
    load_eval_results,
    repair_snowflake_attention_mask,
    repair_snowflake_buffers,
    save_embeddings,
    save_eval_results,
    select_pareto_quality_metric,
    validate_config,
)


@pytest.mark.parametrize("invalid_value", [123, "", "   ", None])
def test_validate_config_rejects_invalid_prompt_names(
    valid_config: dict[str, Any], invalid_value: object
) -> None:
    valid_config["embeddings"]["huggingface"]["mini"] = {
        "model": "microsoft/harrier-oss-v1-270m",
        "query_prompt_name": invalid_value,
    }

    errors = validate_config(valid_config)

    assert any("mini.query_prompt_name" in error for error in errors)


def test_validate_config_rejects_obsolete_visualization_keys(
    valid_config: dict[str, Any],
) -> None:
    valid_config["visualization"] = {"recall_dynamic_xlim": True}

    errors = validate_config(valid_config)

    assert any(
        "recall_dynamic_xlim" in error and "metric_dynamic_xlim" in error
        for error in errors
    )


def test_validate_config_rejects_unavailable_pareto_metric(
    valid_config: dict[str, Any],
) -> None:
    valid_config["visualization"] = {"pareto_quality_metric": "mrr@100"}

    errors = validate_config(valid_config)

    assert any(
        "visualization.pareto_quality_metric" in error
        and "configured search metric" in error
        for error in errors
    )


def test_mteb_data_keeps_only_positive_relevance_in_retrieval_inputs() -> None:
    data = MTEBRetrievalData(
        corpus=pd.DataFrame(
            [
                {"id": 10, "title": "First", "text": "alpha"},
                {"id": 20, "title": "Second", "text": "beta"},
                {"id": 30, "title": "Third", "text": "gamma"},
            ]
        ),
        queries=pd.DataFrame([{"id": 1, "text": "find alpha"}]),
        qrels=pd.DataFrame(
            [
                {"query-id": 1, "corpus-id": 10, "score": 0.5},
                {"query-id": 1, "corpus-id": 20, "score": 0},
                {"query-id": 1, "corpus-id": 30, "score": -1},
            ]
        ),
    )

    assert data.get_documents_list() == [
        {"id": "10", "text": "alpha"},
        {"id": "20", "text": "beta"},
        {"id": "30", "text": "gamma"},
    ]
    assert data.get_queries_list() == [
        {"id": "1", "query": "find alpha", "relevant_ids": ["10"]}
    ]


def test_mteb_data_defaults_missing_relevance_scores() -> None:
    qrels = pd.DataFrame([{"query-id": "q1", "corpus-id": "d1"}])

    data = MTEBRetrievalData(
        corpus=pd.DataFrame([{"id": "d1", "text": "document"}]),
        queries=pd.DataFrame([{"id": "q1", "text": "query"}]),
        qrels=qrels,
    )

    assert "score" not in qrels.columns
    assert data.get_queries_list()[0]["relevant_ids"] == ["d1"]


@pytest.mark.parametrize(
    ("table", "corpus", "queries", "qrels"),
    [
        (
            "corpus",
            pd.DataFrame(columns=["id", "text"]),
            pd.DataFrame([{"id": "q1", "text": "query"}]),
            pd.DataFrame([{"query-id": "q1", "corpus-id": "d1"}]),
        ),
        (
            "queries",
            pd.DataFrame([{"id": "d1", "text": "document"}]),
            pd.DataFrame(columns=["id", "text"]),
            pd.DataFrame([{"query-id": "q1", "corpus-id": "d1"}]),
        ),
        (
            "qrels",
            pd.DataFrame([{"id": "d1", "text": "document"}]),
            pd.DataFrame([{"id": "q1", "text": "query"}]),
            pd.DataFrame(columns=["query-id", "corpus-id"]),
        ),
    ],
)
def test_mteb_data_rejects_empty_tables(
    table: str,
    corpus: pd.DataFrame,
    queries: pd.DataFrame,
    qrels: pd.DataFrame,
) -> None:
    with pytest.raises(ValueError, match=rf"{table}.*empty"):
        MTEBRetrievalData(corpus, queries, qrels)


@pytest.mark.parametrize("table", ["corpus", "queries"])
@pytest.mark.parametrize("bad_text", [None, 12])
def test_mteb_data_rejects_null_or_non_string_text(
    table: str, bad_text: object
) -> None:
    corpus_text = bad_text if table == "corpus" else "document"
    query_text = bad_text if table == "queries" else "query"
    corpus = pd.DataFrame([{"id": "d1", "text": corpus_text}], dtype=object)
    queries = pd.DataFrame([{"id": "q1", "text": query_text}], dtype=object)

    with pytest.raises(ValueError, match=rf"{table}.*text.*1"):
        MTEBRetrievalData(
            corpus,
            queries,
            pd.DataFrame([{"query-id": "q1", "corpus-id": "d1"}]),
        )


@pytest.mark.parametrize("table", ["corpus", "queries"])
def test_mteb_data_rejects_duplicate_ids_after_string_normalization(
    table: str,
) -> None:
    corpus = pd.DataFrame([{"id": "d1", "text": "document"}])
    queries = pd.DataFrame([{"id": "q1", "text": "query"}])
    if table == "corpus":
        corpus = pd.DataFrame(
            [{"id": 1, "text": "first"}, {"id": "1", "text": "second"}]
        )
        corpus_id = 1
    else:
        queries = pd.DataFrame(
            [{"id": 1, "text": "first"}, {"id": "1", "text": "second"}]
        )
        corpus_id = "d1"

    with pytest.raises(ValueError, match=rf"{table}.*id.*duplicate.*1"):
        MTEBRetrievalData(
            corpus,
            queries,
            pd.DataFrame([{"query-id": 1, "corpus-id": corpus_id}]),
        )


@pytest.mark.parametrize("score", ["high", float("nan"), float("inf")])
def test_mteb_data_rejects_non_numeric_or_non_finite_scores(score: object) -> None:
    with pytest.raises(ValueError, match=r"qrels.*score.*1"):
        MTEBRetrievalData(
            pd.DataFrame([{"id": "d1", "text": "document"}]),
            pd.DataFrame([{"id": "q1", "text": "query"}]),
            pd.DataFrame([{"query-id": "q1", "corpus-id": "d1", "score": score}]),
        )


@pytest.mark.parametrize("scores", [[1, 0], [0, 1], [1, 1]])
def test_mteb_data_rejects_duplicate_normalized_qrels(scores: list[int]) -> None:
    with pytest.raises(ValueError, match="qrels.*duplicate.*query/document"):
        MTEBRetrievalData(
            pd.DataFrame({"id": [1], "text": ["document"]}),
            pd.DataFrame({"id": [2], "text": ["query"]}),
            pd.DataFrame(
                {"query-id": [2, "2"], "corpus-id": [1, "1"], "score": scores},
                dtype=object,
            ),
        )


@pytest.mark.parametrize(
    ("qrel_field", "missing_id"),
    [
        ("query-id", "missing-query"),
        ("corpus-id", "missing-doc"),
    ],
)
def test_mteb_data_rejects_qrels_with_missing_references(
    qrel_field: str, missing_id: str
) -> None:
    qrel = {"query-id": "q1", "corpus-id": "d1", "score": 1}
    qrel[qrel_field] = missing_id

    with pytest.raises(ValueError, match=rf"qrels.*{qrel_field}.*{missing_id}"):
        MTEBRetrievalData(
            pd.DataFrame([{"id": "d1", "text": "document"}]),
            pd.DataFrame([{"id": "q1", "text": "query"}]),
            pd.DataFrame([qrel]),
        )


def test_mteb_data_rejects_queries_without_positive_qrels() -> None:
    with pytest.raises(ValueError, match=r"queries.*positive qrels.*q2"):
        MTEBRetrievalData(
            pd.DataFrame([{"id": "d1", "text": "document"}]),
            pd.DataFrame([{"id": "q1", "text": "one"}, {"id": "q2", "text": "two"}]),
            pd.DataFrame(
                [
                    {"query-id": "q1", "corpus-id": "d1", "score": 2.5},
                    {"query-id": "q2", "corpus-id": "d1", "score": 0},
                ]
            ),
        )


@pytest.mark.parametrize(
    ("corpus", "queries", "qrels", "message"),
    [
        (
            pd.DataFrame({"id": ["d1"]}),
            pd.DataFrame({"id": ["q1"], "text": ["query"]}),
            pd.DataFrame({"query-id": ["q1"], "corpus-id": ["d1"]}),
            "Corpus must have",
        ),
        (
            pd.DataFrame({"id": ["d1"], "text": ["document"]}),
            pd.DataFrame({"text": ["query"]}),
            pd.DataFrame({"query-id": ["q1"], "corpus-id": ["d1"]}),
            "Queries must have",
        ),
        (
            pd.DataFrame({"id": ["d1"], "text": ["document"]}),
            pd.DataFrame({"id": ["q1"], "text": ["query"]}),
            pd.DataFrame({"query-id": ["q1"]}),
            "Qrels must have",
        ),
    ],
)
def test_mteb_data_rejects_missing_required_columns(
    corpus: pd.DataFrame,
    queries: pd.DataFrame,
    qrels: pd.DataFrame,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        MTEBRetrievalData(corpus, queries, qrels)


def test_embedding_cache_round_trips_array_and_metadata(tmp_path: Path) -> None:
    embeddings = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    metadata = {"model": "example", "count": 2}

    save_embeddings(embeddings, "cache", tmp_path, metadata)

    loaded_embeddings, loaded_metadata = load_embeddings("cache", tmp_path)
    np.testing.assert_array_equal(loaded_embeddings, embeddings)
    assert loaded_metadata == metadata


def test_eval_cache_round_trips_results(tmp_path: Path) -> None:
    results = {"mrr@10": 0.75, "hit_rate@10": 1.0}

    save_eval_results(results, "cache", tmp_path)

    assert load_eval_results("cache", tmp_path) == results


def test_select_pareto_quality_metric_honors_config_and_uses_numeric_cutoffs() -> None:
    results = [
        {"mrr@3": 0.5, "mrr@10": 0.6, "hit_rate@100": 0.8},
    ]

    assert select_pareto_quality_metric(results, {}) == "mrr@10"
    assert (
        select_pareto_quality_metric(
            results, {"visualization": {"pareto_quality_metric": "hit_rate@100"}}
        )
        == "hit_rate@100"
    )

    with pytest.raises(ValueError, match="pareto_quality_metric"):
        select_pareto_quality_metric(
            results, {"visualization": {"pareto_quality_metric": "ndcg@10"}}
        )


def test_calculate_pareto_flags_uses_quality_and_embedding_latency() -> None:
    results = [
        {
            "model": "fast",
            "model_short": "fast",
            "mrr@10": 0.70,
            "avg_embed_time_ms": 2.0,
        },
        {
            "model": "slow-dominated",
            "model_short": "slow-dominated",
            "mrr@10": 0.60,
            "avg_embed_time_ms": 4.0,
        },
        {
            "model": "accurate",
            "model_short": "accurate",
            "mrr@10": 0.85,
            "avg_embed_time_ms": 6.0,
        },
        {
            "model": "BM25",
            "model_short": "Baseline_BM25",
            "mrr@10": 0.65,
            "avg_embed_time_ms": 0.0,
        },
        {
            "model": "missing",
            "model_short": "missing",
            "mrr@10": None,
            "avg_embed_time_ms": 3.0,
        },
    ]

    assert calculate_pareto_flags(results, "mrr@10") == [
        True,
        False,
        True,
        None,
        None,
    ]


def test_calculate_pareto_flags_keeps_tied_configurations() -> None:
    results = [
        {"model": "a", "mrr@10": 0.7, "avg_embed_time_ms": 2.0},
        {"model": "b", "mrr@10": 0.7, "avg_embed_time_ms": 2.0},
    ]

    assert calculate_pareto_flags(results, "mrr@10") == [True, True]


def test_tradeoff_chart_supports_missing_memory_and_excludes_bm25_cost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    results = [
        {
            "model": "local",
            "model_short": "local",
            "alpha": 1.0,
            "mrr@10": 0.5,
            "hit_rate@10": 0.8,
            "avg_embed_time_ms": 2.0,
            "total_embed_time_ms": 20.0,
            "num_queries": 2,
            "num_documents": 10,
        },
        {
            "model": "api",
            "model_short": "api",
            "alpha": 0.5,
            "mrr@10": 0.5,
            "hit_rate@10": 0.75,
            "avg_embed_time_ms": 3.0,
            "total_embed_time_ms": 30.0,
            "num_queries": 2,
            "num_documents": 10,
        },
        {
            "model": "BM25",
            "model_short": "Baseline_BM25",
            "alpha": 0.0,
            "mrr@10": 0.5,
            "hit_rate@10": 0.7,
            "avg_embed_time_ms": 0.0,
            "total_embed_time_ms": 0.0,
            "num_queries": 2,
            "num_documents": 10,
        },
    ]
    points: set[tuple[float, float]] = set()
    legend_labels: list[str] = []
    savefig = utils.plt.savefig

    def capture_chart(path: Path, **options: Any) -> None:
        axes = utils.plt.gca()
        for artist in axes.collections:
            if isinstance(artist, PathCollection):
                points.update(tuple(point) for point in artist.get_offsets().tolist())
        legend_labels.extend(
            label.get_text() for label in axes.get_legend().get_texts()
        )
        savefig(path, **options)

    monkeypatch.setattr(utils.plt, "savefig", capture_chart)

    create_tradeoff_visualization(
        results,
        memory_data={"local": {"peak_memory_mb": 100.0}},
        output_dir=tmp_path,
        timestamp="20260101_120000",
        config={"visualization": {"pareto_quality_metric": "hit_rate@10"}},
    )

    assert points == {(2.0, 0.8), (3.0, 0.75)}
    assert {"local", "api"}.issubset(legend_labels)
    assert any("Memory not measured" in label for label in legend_labels)
    assert (
        (tmp_path / "tradeoff_20260101_120000.png")
        .read_bytes()
        .startswith(b"\x89PNG\r\n\x1a\n")
    )


class _FakeEmbeddings(torch.nn.Module):
    def __init__(self, position_ids: object) -> None:
        super().__init__()
        if isinstance(position_ids, torch.Tensor):
            self.register_buffer("position_ids", position_ids, persistent=False)
        else:
            self.position_ids = position_ids


class _FakeSentenceTransformer:
    def __init__(self, position_ids: object) -> None:
        embeddings = _FakeEmbeddings(position_ids)
        auto_model = SimpleNamespace(embeddings=embeddings)
        self.module = SimpleNamespace(auto_model=auto_model)

    def _first_module(self) -> object:
        return self.module


@pytest.mark.parametrize(
    ("mask", "weights"),
    [
        pytest.param(
            torch.tensor([[1, 1, 0], [1, 0, 0]]),
            torch.tensor([[[[0.5, 0.5, 0.0]]], [[[1.0, 0.0, 0.0]]]]),
            id="padding",
        ),
        pytest.param(
            torch.tensor([[[1, 1, 0], [0, 1, 0], [1, 0, 1]]]),
            torch.tensor([[[[0.5, 0.5, 0.0], [0.0, 1.0, 0.0], [0.5, 0.0, 0.5]]]]),
            id="pairwise",
        ),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_repair_snowflake_attention_mask_preserves_padding_and_dtype(
    dtype: torch.dtype, mask: torch.Tensor, weights: torch.Tensor
) -> None:
    model = _FakeSentenceTransformer(torch.arange(3))
    auto_model = model.module.auto_model
    auto_model.dtype = dtype
    repair_snowflake_attention_mask(model, "Snowflake/model")
    bias = auto_model.get_extended_attention_mask(mask, (len(mask), 3))

    assert bias.dtype == dtype
    assert bias.device == mask.device
    torch.testing.assert_close(bias.softmax(dim=-1), weights.to(dtype=dtype))


def test_repair_snowflake_attention_mask_preserves_existing_method() -> None:
    model = _FakeSentenceTransformer(torch.arange(3))
    sentinel = object()
    model.module.auto_model.get_extended_attention_mask = sentinel

    assert repair_snowflake_attention_mask(model, "Snowflake/model") is False
    assert model.module.auto_model.get_extended_attention_mask is sentinel


def test_repair_snowflake_attention_mask_leaves_other_models_unchanged() -> None:
    model = _FakeSentenceTransformer(torch.arange(3))

    assert repair_snowflake_attention_mask(model, "other/model") is False
    assert not hasattr(model.module.auto_model, "get_extended_attention_mask")


def test_repair_snowflake_attention_mask_rejects_invalid_dimensions() -> None:
    model = _FakeSentenceTransformer(torch.arange(3))
    repair_snowflake_attention_mask(model, "Snowflake/model")

    with pytest.raises(ValueError, match="2 or 3 dimensions"):
        model.module.auto_model.get_extended_attention_mask(torch.ones(3), (1, 3))


def test_repair_snowflake_buffers_resets_corrupted_position_ids() -> None:
    model = _FakeSentenceTransformer(
        torch.tensor([0, 4320601048, -1], dtype=torch.long)
    )

    repaired = repair_snowflake_buffers(
        model,
        "Snowflake/snowflake-arctic-embed-m-v2.0",
    )

    assert repaired is True
    assert model.module.auto_model.embeddings.position_ids.tolist() == [0, 1, 2]


def test_repair_snowflake_buffers_rebuilds_rotary_with_valid_ids() -> None:
    class RotaryEmbeddings(_FakeEmbeddings):
        def __init__(self) -> None:
            super().__init__(torch.arange(3))
            self.rotary_emb = torch.nn.Module()
            self.rotary_emb.register_buffer(
                "cos_cached", torch.full((3,), float("nan"))
            )

        def _init_rope(self, config: Any) -> None:
            self.rotary_emb = torch.nn.Module()
            self.rotary_emb.register_buffer(
                "cos_cached", torch.ones(config.max_position_embeddings)
            )

    model = _FakeSentenceTransformer(torch.arange(3))
    model.module.auto_model.embeddings = RotaryEmbeddings()
    model.module.auto_model.config = SimpleNamespace(max_position_embeddings=3)

    assert repair_snowflake_buffers(model, "Snowflake/model") is True
    rotary = model.module.auto_model.embeddings.rotary_emb
    torch.testing.assert_close(rotary.cos_cached, torch.ones(3))


@pytest.mark.parametrize(
    ("model_id", "position_ids"),
    [
        ("sentence-transformers/all-MiniLM-L6-v2", torch.tensor([5, -1])),
        ("Snowflake/model", torch.arange(3)),
        ("Snowflake/model", torch.ones((2, 2))),
        ("Snowflake/model", [0, 1]),
    ],
)
def test_repair_snowflake_buffers_leaves_inapplicable_buffers_unchanged(
    model_id: str, position_ids: object
) -> None:
    model = _FakeSentenceTransformer(position_ids)

    assert repair_snowflake_buffers(model, model_id) is False
