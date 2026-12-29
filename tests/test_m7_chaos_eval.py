import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evals.fault_injector import get_24_chaos_scenarios
from evals.run_benchmarks import evaluate_three_architectures


def test_24_chaos_scenarios_and_3way_ablation() -> None:
    scenarios = get_24_chaos_scenarios()
    assert len(scenarios) == 24
    assert len({scenario.scenario_id for scenario in scenarios}) == 24

    summary = evaluate_three_architectures(export_results=True)
    blind = summary.loc[
        summary["Architecture"].str.startswith("1.")
    ].iloc[0]
    naive = summary.loc[
        summary["Architecture"].str.startswith("2.")
    ].iloc[0]
    sentinel = summary.loc[
        summary["Architecture"].str.startswith("3.")
    ].iloc[0]

    assert blind["Model Poisoning Rate (%)"] > 60.0
    assert naive["Silent Data-Loss Rate (%)"] > 50.0
    assert sentinel["Model Poisoning Rate (%)"] == 0.0
    assert sentinel["Silent Data-Loss Rate (%)"] == 0.0
    assert sentinel["Correct Root-Cause Action (%)"] >= 95.0

    repo_root = Path(__file__).resolve().parents[1]
    json_path = repo_root / "evals" / "benchmark_results.json"
    markdown_path = repo_root / "evals" / "benchmark_results.md"
    assert json_path.is_file()
    assert markdown_path.is_file()

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["scenario_count"] == 24
    assert payload["architectures"] == summary.to_dict(orient="records")
    assert len(payload["scenarios"]) == 24
