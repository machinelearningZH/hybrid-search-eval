import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from datasets import Dataset, DatasetDict

import download_mteb_datasets
import list_retrieval_datasets
from _core.utils import load_mteb_retrieval_data_from_dir
from download_mteb_datasets import (
    resolve_dataset_configs,
    sample_retrieval_frames,
    select_dataset_splits,
)


@pytest.mark.parametrize(
    ("selector", "repository"),
    [
        ("BEIR", "example/beir"),
        ("MTEB(en)", "example/english"),
        ("Custom(en)", "example/english"),
        (" GER ", "example/german-latest"),
        ("MTEB(de, v2)", "example/german-latest"),
        ("zh", "example/chinese"),
    ],
)
def test_dataset_listing_resolves_benchmark_selectors(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, selector: str, repository: str
) -> None:
    registry = {
        name: SimpleNamespace(
            name=name,
            aliases=aliases,
            tasks=[
                SimpleNamespace(
                    metadata={"type": "Retrieval", "dataset": {"path": path}}
                )
            ],
        )
        for name, path, aliases in [
            ("BEIR", "example/beir", []),
            ("MTEB(eng, v2)", "example/english", ["Custom(en)"]),
            ("MTEB(eng, v11)", "example/english-new", []),
            ("MTEB(deu, v3)", "example/german-old", []),
            ("MTEB(deu, classic)", "example/german-classic", []),
            ("MTEB(deu, v10)", "example/german-latest", []),
            ("MTEB(cmn, v2)", "example/chinese", []),
        ]
    }
    output_path = tmp_path / "datasets.json"
    monkeypatch.setitem(
        sys.modules,
        "mteb",
        SimpleNamespace(
            get_benchmarks=registry.values, get_benchmark=registry.__getitem__
        ),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "list_retrieval_datasets.py",
            "--benchmark",
            selector,
            "--format",
            "json",
            "--out",
            str(output_path),
        ],
    )

    assert list_retrieval_datasets.main() == 0
    assert json.loads(output_path.read_text()) == [
        {"dataset_path": repository, "dataset_revision": ""}
    ]


@pytest.mark.parametrize(
    ("extra_options", "expected"),
    [
        (
            [],
            ["example/retrieval,a,A;Z", "example/retrieval,b,A", "example/variant,,I"],
        ),
        (["--strict"], ["example/retrieval,a,A;Z", "example/retrieval,b,A"]),
    ],
    ids=["retrieval-variants", "strict"],
)
def test_dataset_listing_filters_tasks_and_groups_revisions(
    monkeypatch: pytest.MonkeyPatch, extra_options: list[str], expected: list[str]
) -> None:
    tasks = [
        SimpleNamespace(
            metadata={
                "name": name,
                "type": "Retrieval",
                "dataset": {"path": "example/retrieval", "revision": revision},
            }
        )
        for name, revision in [("Z", "a"), ("A", "b"), ("A", "a"), ("Z", "a")]
    ]
    tasks.extend(
        [
            SimpleNamespace(
                metadata=SimpleNamespace(
                    name="I",
                    type="InstructionRetrieval",
                    dataset={"path": "example/variant"},
                )
            ),
            SimpleNamespace(
                metadata={
                    "name": "C",
                    "type": "Classification",
                    "dataset": {"path": "example/classification"},
                }
            ),
        ]
    )
    output = io.StringIO()
    monkeypatch.setattr(sys, "stdout", output)
    monkeypatch.setitem(
        sys.modules, "mteb", SimpleNamespace(get_tasks=lambda **_kwargs: tasks)
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "list_retrieval_datasets.py",
            "--format",
            "csv",
            "--include-task-names",
            *extra_options,
        ],
    )

    assert list_retrieval_datasets.main() == 0
    assert output.getvalue().splitlines() == [
        "dataset_path,dataset_revision,tasks",
        *expected,
    ]


def test_dataset_listing_closes_file_when_writing_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class UnwritableFile(io.StringIO):
        def write(self, _value: str) -> int:
            raise OSError("write failed")

    output = UnwritableFile()

    monkeypatch.setattr(
        sys,
        "argv",
        ["list_retrieval_datasets.py", "--format", "json", "--out", "output.json"],
    )
    monkeypatch.setattr(
        list_retrieval_datasets, "open", lambda *args, **kwargs: output, raising=False
    )
    monkeypatch.setitem(
        sys.modules, "mteb", SimpleNamespace(get_tasks=lambda **_kwargs: [])
    )

    with pytest.raises(OSError, match="write failed"):
        list_retrieval_datasets.main()
    assert output.closed


def test_resolve_dataset_configs_rejects_missing_qrels_and_ambiguous_language() -> None:
    with pytest.raises(ValueError, match="qrels configuration"):
        resolve_dataset_configs(["corpus", "queries"], language=None)
    with pytest.raises(ValueError, match="multiple languages.*--language"):
        resolve_dataset_configs(
            [
                "de-corpus",
                "de-queries",
                "de-qrels",
                "en-corpus",
                "en-queries",
                "en-qrels",
            ],
            language=None,
        )


@pytest.mark.parametrize(
    ("qrels_configs", "expected"),
    [(["default"], "default"), (["default", "qrels"], "qrels")],
    ids=["legacy", "prefer-explicit-qrels"],
)
def test_standard_qrels_configuration_supports_legacy_default(
    qrels_configs: list[str], expected: str
) -> None:
    selection = resolve_dataset_configs(
        ["corpus", "queries", *qrels_configs], language=None
    )

    assert selection.qrels == expected


def test_select_dataset_splits_rejects_ambiguous_qrels() -> None:
    with pytest.raises(ValueError, match="multiple evaluation splits.*--split"):
        select_dataset_splits(
            corpus_datasets={"corpus": "corpus-data"},
            queries_datasets={"queries": "queries-data"},
            qrels_datasets={"train": "train-qrels", "test": "test-qrels"},
            evaluation_split=None,
        )


def _retrieval_frames() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    corpus = pd.DataFrame(
        [{"id": f"d{i}", "text": f"document {i}"} for i in range(1, 13)]
    )
    queries = pd.DataFrame([{"id": f"q{i}", "text": f"query {i}"} for i in range(1, 7)])
    qrels = pd.DataFrame(
        [{"query-id": f"q{i}", "corpus-id": f"d{i}", "score": 1} for i in range(1, 7)]
    )
    return corpus, queries, qrels


def test_query_led_sampling_is_deterministic_and_has_no_orphans() -> None:
    corpus, queries, qrels = _retrieval_frames()

    first = sample_retrieval_frames(corpus, queries, qrels, corpus_size=5, seed=7)
    repeated = sample_retrieval_frames(corpus, queries, qrels, corpus_size=5, seed=7)
    other_seed = sample_retrieval_frames(corpus, queries, qrels, corpus_size=5, seed=8)

    pd.testing.assert_frame_equal(first.corpus, repeated.corpus)
    pd.testing.assert_frame_equal(first.queries, repeated.queries)
    pd.testing.assert_frame_equal(first.qrels, repeated.qrels)
    assert first.queries["id"].tolist() != other_seed.queries["id"].tolist()
    assert len(first.corpus) == len(first.queries) == 5
    assert set(first.qrels["query-id"]) == set(first.queries["id"])
    assert set(first.qrels["corpus-id"]) == set(first.corpus["id"])
    expected_judgments = qrels[qrels["query-id"].isin(first.queries["id"])]
    pd.testing.assert_frame_equal(
        first.qrels, expected_judgments.reset_index(drop=True)
    )


def test_query_led_sampling_keeps_all_positives_even_above_requested_size() -> None:
    corpus = pd.DataFrame(
        [{"id": f"d{i}", "text": f"document {i}"} for i in range(1, 5)]
    )
    queries = pd.DataFrame([{"id": "q1", "text": "query"}])
    qrels = pd.DataFrame(
        [{"query-id": "q1", "corpus-id": f"d{i}", "score": 1} for i in range(1, 4)]
    )

    sampled = sample_retrieval_frames(corpus, queries, qrels, corpus_size=2, seed=1)

    assert sampled.corpus["id"].tolist() == ["d1", "d2", "d3"]
    pd.testing.assert_frame_equal(sampled.qrels, qrels)
    assert sampled.stats["requested_corpus_size"] == 2
    assert sampled.stats["sampled_corpus_size"] == 3
    assert sampled.stats["positive_document_coverage"] == 1.0


def test_download_cli_persists_selected_split_and_judgments(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    corpus = Dataset.from_dict(
        {"_id": [1, 2, 3, 4], "text": ["eins", "zwei", "drei", "vier"]}
    )
    test_queries = Dataset.from_dict(
        {"_id": [11, 12, 13], "text": ["elf", "zwölf", "unjudged"]}
    )
    test_judgments = Dataset.from_dict(
        {
            "query-id": [11, 11, 12, 11],
            "corpus-id": [1, 2, 3, 4],
            "score": [2.0, 1.0, 0.5, 0.0],
        }
    )
    train_queries = Dataset.from_dict({"_id": [21], "text": ["train query"]})
    train_judgments = Dataset.from_dict(
        {"query-id": [21], "corpus-id": [4], "score": [1]}
    )
    configurations = {
        "de-corpus": DatasetDict(corpus=corpus),
        "de-queries": DatasetDict(test=test_queries, train=train_queries),
        "de-qrels": DatasetDict(test=test_judgments, train=train_judgments),
    }

    def config_names(repository: str, *, revision: str) -> list[str]:
        assert (repository, revision) == ("example/retrieval", "abc123")
        return [*configurations, "en-corpus", "en-queries", "en-qrels"]

    def load_dataset(repository: str, *, name: str, revision: str) -> DatasetDict:
        assert (repository, revision) == ("example/retrieval", "abc123")
        return configurations[name]

    monkeypatch.setattr(
        download_mteb_datasets, "get_dataset_config_names", config_names
    )
    monkeypatch.setattr(download_mteb_datasets, "load_dataset", load_dataset)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "download_mteb_datasets.py",
            "example/retrieval",
            "--output-dir",
            str(tmp_path),
            "--revision",
            "abc123",
            "--language",
            "de",
            "--split",
            "test",
            "--sample",
            "2",
            "--query-sample",
            "2",
            "--seed",
            "17",
        ],
    )

    assert download_mteb_datasets.main() == 0

    dataset_dir = tmp_path / "retrieval_de"
    retrieval = load_mteb_retrieval_data_from_dir(str(dataset_dir))
    assert retrieval.corpus.set_index("id")["text"].to_dict() == {
        "1": "eins",
        "2": "zwei",
        "3": "drei",
    }
    assert {query["id"]: query["query"] for query in retrieval.get_queries_list()} == {
        "11": "elf",
        "12": "zwölf",
    }
    assert retrieval.qrels.set_index(["query-id", "corpus-id"])["score"].to_dict() == {
        ("11", "1"): 2.0,
        ("11", "2"): 1.0,
        ("12", "3"): 0.5,
    }
    manifest = json.loads((dataset_dir / "dataset_manifest.json").read_text())
    assert manifest["repository"] == "example/retrieval"
    assert manifest["revision"] == "abc123"
    assert manifest["language"] == "de"
    assert manifest["configurations"] == {
        "corpus": "de-corpus",
        "queries": "de-queries",
        "qrels": "de-qrels",
    }
    assert manifest["splits"] == {
        "corpus": "corpus",
        "queries": "test",
        "qrels": "test",
        "evaluation": "test",
    }
    assert manifest["fingerprints"] == {
        "corpus": corpus._fingerprint,
        "queries": test_queries._fingerprint,
        "qrels": test_judgments._fingerprint,
    }
    sampling = manifest["sampling"]
    assert sampling["seed"] == 17
    assert sampling["sampled_corpus_size"] == len(retrieval.corpus)
    assert sampling["sampled_query_size"] == len(retrieval.queries)
    assert sampling["sampled_qrels_size"] == len(retrieval.qrels)
    assert sampling["positive_document_coverage"] == 1.0
