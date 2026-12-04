import os
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

import generate_evals


@pytest.mark.parametrize(
    ("section", "override", "diagnostic"),
    [
        pytest.param(
            "search",
            {"metrics": {"mrr_k": [], "hit_rate_k": [10]}},
            "search.metrics.mrr_k",
            id="empty-cutoffs",
        ),
        pytest.param(
            "embeddings",
            {"colbert": {"legacy": "example/colbert"}},
            "Remove embeddings.colbert",
            id="colbert-with-supported-model",
        ),
    ],
)
def test_invalid_evaluation_config_exits_without_creating_outputs(
    tmp_path: Path,
    valid_config: dict[str, Any],
    section: str,
    override: dict[str, Any],
    diagnostic: str,
) -> None:
    config_path = tmp_path / "invalid.yaml"
    valid_config[section].update(override)
    embeddings_dir = tmp_path / "embeddings"
    evals_dir = tmp_path / "evals"
    valid_config["embeddings"]["cache_dir"] = str(embeddings_dir)
    valid_config["evals"] = {"cache_dir": str(evals_dir)}
    config_path.write_text(yaml.safe_dump(valid_config))

    result = subprocess.run(
        ["uv", "run", "--no-sync", "generate_evals.py", "--config", str(config_path)],
        cwd=Path(generate_evals.__file__).parent,
        env={
            **os.environ,
            "HF_HUB_OFFLINE": "1",
            "UV_NO_CACHE": "1",
            "UV_OFFLINE": "1",
            "UV_PYTHON_DOWNLOADS": "never",
        },
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )

    assert result.returncode == 1, result.stderr
    assert diagnostic in result.stdout
    assert not embeddings_dir.exists()
    assert not evals_dir.exists()
    assert not Path(valid_config["output"]["results_dir"]).exists()


def test_occupied_weaviate_ports_fail_without_using_the_existing_server(
    evaluation_runtime: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail_startup(**_kwargs: Any) -> None:
        raise generate_evals.WeaviateStartUpError("already listening on ports")

    def unexpected_connection(**_kwargs: Any) -> None:
        pytest.fail("evaluation attempted to connect to a server it does not own")

    monkeypatch.setattr(generate_evals.weaviate, "connect_to_embedded", fail_startup)
    monkeypatch.setattr(
        generate_evals.weaviate, "connect_to_local", unexpected_connection
    )

    assert generate_evals.main() == 1
    assert evaluation_runtime.encoded == []
    assert evaluation_runtime.searched == []
    assert not Path(evaluation_runtime.config["output"]["results_dir"]).exists()
