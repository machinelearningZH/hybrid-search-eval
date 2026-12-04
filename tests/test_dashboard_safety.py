import json
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from _core.utils import create_html_dashboard


class DashboardParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.tags: list[tuple[str, dict[str, str | None]]] = []
        self.scripts: list[str] = []
        self.visible_text: list[str] = []
        self.script_open = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.tags.append((tag, dict(attrs)))
        if tag == "script":
            self.script_open = True
            self.scripts.append("")

    def handle_endtag(self, tag: str) -> None:
        if tag == "script":
            self.script_open = False

    def handle_data(self, data: str) -> None:
        if self.script_open:
            self.scripts[-1] += data
        else:
            self.visible_text.append(data)

    def result_rows(self) -> list[dict[str, Any]]:
        for script in self.scripts:
            _before, assignment, value = script.partition("const resultsData =")
            if assignment:
                rows, _end = json.JSONDecoder().raw_decode(value.lstrip())
                return rows
        raise AssertionError("Dashboard is missing its embedded results")


def test_dashboard_treats_names_and_metric_labels_as_text(tmp_path: Path) -> None:
    project = '<img id="project-markup">'
    model = '</script><img id="model-markup">'
    short_name = "<svg> & model"
    metric = 'mrr@10" data-marker="metric-markup'
    result = {
        "model": model,
        "model_short": short_name,
        "alpha": 1.0,
        metric: 0.8,
        "avg_embed_time_ms": 2.0,
        "total_embed_time_ms": 20.0,
        "num_queries": 2,
        "num_documents": 10,
    }

    create_html_dashboard(
        [result],
        {},
        tmp_path,
        "20260101_120000",
        {"project_id": project, "visualization": {"pareto_quality_metric": metric}},
    )

    dashboard = (tmp_path / "dashboard_20260101_120000.html").read_text()
    parsed = DashboardParser()
    parsed.feed(dashboard)
    assert project in "".join(parsed.visible_text)
    assert all(
        attrs.get("id") not in {"project-markup", "model-markup"}
        for _, attrs in parsed.tags
    )
    assert all("data-marker" not in attrs for _, attrs in parsed.tags)
    (row,) = parsed.result_rows()
    assert row["model"] == model
    assert row["model_short"] == short_name
    assert row[metric] == 0.8
    assert any(attrs.get("data-sort") == metric for _, attrs in parsed.tags)
    # Keep names out of the HTML assembled by the client-side row renderer.
    assert all(
        "${row.model}" not in script and "${row.model_short}" not in script
        for script in parsed.scripts
    )


def test_dashboard_preserves_quality_and_costs_for_each_configuration(
    tmp_path: Path,
) -> None:
    results = [
        {
            "model": "fast",
            "model_short": "fast",
            "alpha": 1.0,
            "mrr@10": 0.6,
            "hit_rate@5": 0.8,
            "avg_embed_time_ms": 2.0,
        },
        {
            "model": "slow",
            "model_short": "slow",
            "alpha": 1.0,
            "mrr@10": 0.7,
            "hit_rate@5": 0.7,
            "avg_embed_time_ms": 4.0,
        },
        {
            "model": "BM25",
            "model_short": "Baseline_BM25",
            "alpha": 0.0,
            "mrr@10": 0.5,
            "hit_rate@5": 0.6,
            "avg_embed_time_ms": 0.0,
        },
    ]
    for result in results:
        result.update(num_queries=2, num_documents=10)
    create_html_dashboard(
        results,
        {"fast": {"peak_memory_mb": 0.0}},
        tmp_path,
        "20260101_120000",
        {"visualization": {"pareto_quality_metric": "hit_rate@5"}},
    )

    parsed = DashboardParser()
    parsed.feed((tmp_path / "dashboard_20260101_120000.html").read_text())

    assert {
        row["model"]: (row["is_pareto"], row["avg_embed_time_ms"], row["memory_mb"])
        for row in parsed.result_rows()
    } == {
        "fast": (True, 2.0, 0.0),
        "slow": (False, 4.0, None),
        "BM25": (None, None, None),
    }
