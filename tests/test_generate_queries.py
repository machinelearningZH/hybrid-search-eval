import json
import sys
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pandas as pd
import pytest
from openai import APIConnectionError, OpenAI

import generate_queries
from _core.utils import load_mteb_retrieval_data_from_dir
from generate_queries import generate_queries_for_document, load_documents_from_file


@pytest.mark.usefixtures("offline_tokenizer")
def test_generate_queries_propagates_programming_errors() -> None:
    def fail(**_kwargs: Any) -> object:
        raise TypeError("invalid request arguments")

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=fail))
    )
    with pytest.raises(TypeError, match="invalid request arguments"):
        generate_queries_for_document(client, "document", 1, "test", 2, 100, 0.2, 50)


@pytest.mark.usefixtures("offline_tokenizer")
@pytest.mark.parametrize(
    ("failed_attempts", "expected"),
    [(1, ["query"]), (2, [])],
    ids=["recovery", "exhaustion"],
)
def test_generate_queries_retries_api_connection_errors(
    monkeypatch: pytest.MonkeyPatch,
    failed_attempts: int,
    expected: list[str],
) -> None:
    attempts = 0

    def complete(**_kwargs: Any) -> object:
        nonlocal attempts
        attempts += 1
        if attempts <= failed_attempts:
            raise APIConnectionError(
                request=httpx.Request("POST", "https://example.test")
            )
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="query"))]
        )

    monkeypatch.setattr(generate_queries.time, "sleep", lambda _seconds: None)
    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=complete))
    )
    assert (
        generate_queries_for_document(client, "document", 1, "test", 2, 100, 0.2, 50)
        == expected
    )
    assert attempts == 2


def test_load_documents_from_csv_generates_string_ids_and_selects_columns(
    tmp_path: Path,
) -> None:
    path = tmp_path / "documents.csv"
    pd.DataFrame({"text": ["first", "second"], "ignored": ["x", "y"]}).to_csv(
        path, index=False
    )

    documents = load_documents_from_file(path)

    assert documents.to_dict("records") == [
        {"id": "doc_0", "text": "first"},
        {"id": "doc_1", "text": "second"},
    ]


def test_load_documents_from_parquet_normalizes_existing_numeric_ids(
    tmp_path: Path,
) -> None:
    path = tmp_path / "documents.parquet"
    pd.DataFrame({"id": [12, 3], "text": ["first", "second"]}).to_parquet(
        path, index=False
    )

    assert load_documents_from_file(path).to_dict("records") == [
        {"id": "12", "text": "first"},
        {"id": "3", "text": "second"},
    ]


def test_load_documents_rejects_unsupported_or_incomplete_input(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="Unsupported file format"):
        load_documents_from_file(tmp_path / "documents.txt")

    path = tmp_path / "documents.csv"
    pd.DataFrame({"body": ["missing text column"]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="must have a 'text' column"):
        load_documents_from_file(path)


def test_load_documents_rejects_null_ids(tmp_path: Path) -> None:
    path = tmp_path / "documents.csv"
    pd.DataFrame({"id": [None], "text": ["document"]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="non-null"):
        load_documents_from_file(path)


@pytest.mark.usefixtures("offline_tokenizer")
@pytest.mark.parametrize(
    ("content", "expected"),
    [
        (
            (
                "\n3D printing\n2026 tax rules\n3.14 approximation\n.NET runtime\n-5 degrees"
                "\n1. numbered\n2) parenthesized\n1. \n- \n- bullet\n* additional query\n"
            ),
            [
                "3D printing",
                "2026 tax rules",
                "3.14 approximation",
                ".NET runtime",
                "-5 degrees",
                "numbered",
                "parenthesized",
                "bullet",
            ],
        ),
        (None, []),
    ],
    ids=["list-formatting-and-limit", "missing-content"],
)
def test_generate_queries_extracts_search_text(
    content: str | None, expected: list[str]
) -> None:
    response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
    )
    client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=lambda **_kwargs: response)
        )
    )

    assert (
        generate_queries_for_document(client, "document", 8, "test", 1, 100, 0.2, 50)
        == expected
    )


def test_generate_all_queries_preserves_source_order_and_ids_after_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    documents = pd.DataFrame(
        {"id": ["first", "second"], "text": ["one", "two"]}, index=[8, 3]
    )
    fail_first = False

    def worker(idx: int, doc_id: str, *_args: Any) -> tuple[int, str, list[str]]:
        if fail_first and doc_id == "first":
            raise OSError("offline failure")
        return idx, doc_id, [f"{doc_id} query", f"{doc_id} another"]

    monkeypatch.setattr(generate_queries, "process_document_worker", worker)
    monkeypatch.setattr(
        generate_queries, "as_completed", lambda futures: reversed(list(futures))
    )
    kwargs = {
        "documents_df": documents,
        "num_queries_per_doc": 2,
        "api_key": "test",
        "model": "test",
        "max_workers": 2,
        "max_retries": 1,
        "max_document_tokens": 100,
        "temperature": 0.2,
        "max_output_tokens": 50,
    }

    queries, qrels = generate_queries.generate_all_queries(**kwargs)

    assert queries["id"].tolist() == [
        "first::query_0",
        "first::query_1",
        "second::query_0",
        "second::query_1",
    ]
    assert queries["text"].tolist() == [
        "first query",
        "first another",
        "second query",
        "second another",
    ]
    assert qrels["corpus-id"].tolist() == ["first", "first", "second", "second"]
    assert qrels["query-id"].tolist() == queries["id"].tolist()

    fail_first = True
    remaining_queries, remaining_qrels = generate_queries.generate_all_queries(**kwargs)
    assert remaining_queries["id"].tolist() == ["second::query_0", "second::query_1"]
    assert remaining_qrels["corpus-id"].tolist() == ["second", "second"]


@pytest.mark.parametrize(
    ("ids", "num_queries", "message"),
    [
        ([], 1, "nonempty"),
        (["first"], 0, "positive"),
        ([None], 1, "non-null"),
        ([1, "1"], 1, "unique"),
    ],
)
def test_generate_all_queries_rejects_invalid_identity_before_requests(
    monkeypatch: pytest.MonkeyPatch, ids: list[Any], num_queries: int, message: str
) -> None:
    def unexpected_request(**_kwargs: Any) -> None:
        pytest.fail("invalid input must not reach the provider")

    monkeypatch.setattr(generate_queries, "OpenAI", unexpected_request)
    with pytest.raises(ValueError, match=message):
        generate_queries.generate_all_queries(
            pd.DataFrame({"id": ids, "text": ["document"] * len(ids)}),
            num_queries,
            "test",
            "test",
            1,
            1,
            100,
            0.2,
            50,
        )


@pytest.fixture
def query_cli(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    input_path = tmp_path / "input.csv"
    config_path = tmp_path / "config.yaml"
    output_dir = tmp_path / "output"
    input_path.write_text("id,text\nfirst,source maple\nsecond,source cedar\n")
    config_path.write_text(
        "query_generation:\n  ollama:\n    model: configured-model\n    max_workers: 2\n"
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generate_queries.py",
            str(input_path),
            "--provider",
            "ollama",
            "--ollama-url",
            "http://ollama.test/v1",
            "--config",
            str(config_path),
            "--model",
            "override-model",
            "--num-queries",
            "2",
            "--output-dir",
            str(output_dir),
        ],
    )
    monkeypatch.setattr(generate_queries, "load_dotenv", lambda: None)
    return output_dir


@pytest.mark.usefixtures("offline_tokenizer")
@pytest.mark.parametrize(
    ("maple", "cedar", "status", "exit_status", "actual", "incomplete"),
    [
        ("one\ntwo", "three\nfour", "complete", 0, 4, []),
        ("one", "three\nfour", "partial", 1, 3, [("first", 1)]),
        (None, None, "failed", 1, 0, [("first", 0), ("second", 0)]),
    ],
    ids=["complete", "partial", "failed"],
)
def test_query_cli_records_status_and_writes_readable_retrieval_data(
    monkeypatch: pytest.MonkeyPatch,
    query_cli: Path,
    maple: str | None,
    cedar: str | None,
    status: str,
    exit_status: int,
    actual: int,
    incomplete: list[tuple[str, int]],
) -> None:
    output_dir = query_cli
    existing_files = {}
    if actual == 0:
        output_dir.mkdir()
        existing_files = {
            name: b"existing dataset"
            for name in ("corpus.parquet", "queries.parquet", "qrels.parquet")
        }
        for name, content in existing_files.items():
            (output_dir / name).write_bytes(content)

    received_sources: list[str] = []

    def complete(request: httpx.Request) -> httpx.Response:
        assert request.url == "http://ollama.test/v1/chat/completions"
        body = json.loads(request.content)
        assert body["model"] == "override-model"
        prompt = next(
            message["content"]
            for message in body["messages"]
            if message["role"] == "user"
        )
        source, content = next(
            (source, content)
            for source, content in (("source maple", maple), ("source cedar", cedar))
            if source in prompt
        )
        received_sources.append(source)
        return httpx.Response(
            200, json={"choices": [{"message": {"content": content}}]}
        )

    with httpx.Client(transport=httpx.MockTransport(complete)) as http_client:
        monkeypatch.setattr(
            generate_queries, "OpenAI", partial(OpenAI, http_client=http_client)
        )
        assert generate_queries.main() == exit_status

    assert sorted(received_sources) == ["source cedar", "source maple"]
    summary = json.loads((output_dir / "generation_summary.json").read_text())
    assert summary == {
        "status": status,
        "requested_queries": 4,
        "actual_queries": actual,
        "incomplete_documents": [
            {"source_id": source, "requested_queries": 2, "actual_queries": count}
            for source, count in incomplete
        ],
    }
    if actual == 0:
        assert {
            name: (output_dir / name).read_bytes() for name in existing_files
        } == existing_files
    else:
        retrieval = load_mteb_retrieval_data_from_dir(str(output_dir))
        assert retrieval.corpus["text"].tolist() == ["source maple", "source cedar"]
        assert [
            (query["query"], query["relevant_ids"])
            for query in retrieval.get_queries_list()
        ] == [
            (query, [source])
            for source, content in (("first", maple), ("second", cedar))
            for query in (content or "").splitlines()
        ]


def test_query_cli_returns_failure_on_output_write_error(
    monkeypatch: pytest.MonkeyPatch, query_cli: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    query_cli.write_bytes(b"regular file at the output path")
    monkeypatch.setattr(
        generate_queries,
        "process_document_worker",
        lambda idx, doc_id, *_args: (idx, doc_id, ["first query", "second query"]),
    )

    assert generate_queries.main() == 1
    assert "Error saving generation output" in capsys.readouterr().out
    assert query_cli.read_bytes() == b"regular file at the output path"
