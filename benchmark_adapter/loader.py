"""Load reviewed MAPLE-Bench scenarios or explicit YAML files without side effects."""

from pathlib import Path

import yaml
from pydantic import ValidationError

from benchmark_adapter.schema import ScenarioDefinition


class ScenarioLoadError(ValueError):
    """Raised when a scenario file cannot be parsed or validated."""


def load_scenario(path: str | Path) -> ScenarioDefinition:
    """Load one YAML scenario and attach its path to any validation failure."""

    scenario_path = Path(path)
    try:
        raw_text = scenario_path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise ScenarioLoadError(f"Scenario not found: {scenario_path}") from exc

    try:
        raw_scenario = yaml.safe_load(raw_text)
    except yaml.YAMLError as exc:
        raise ScenarioLoadError(f"Invalid YAML in scenario: {scenario_path}") from exc

    if not isinstance(raw_scenario, dict):
        raise ScenarioLoadError(f"Scenario must be a YAML mapping: {scenario_path}")

    try:
        return ScenarioDefinition.model_validate(raw_scenario)
    except ValidationError as exc:
        raise ScenarioLoadError(f"Invalid scenario {scenario_path}: {exc}") from exc


def load_scenarios(
    directory: str | Path | None = None,
) -> tuple[ScenarioDefinition, ...]:
    """Load MAPLE-Bench by default, or YAML from an explicit directory."""

    if directory is None:
        from benchmark_adapter.release import load_maple_bench

        return tuple(case.scenario for case in load_maple_bench().cases)
    scenario_directory = Path(directory)
    paths = sorted(scenario_directory.glob("*.yaml"))
    if not paths:
        raise ScenarioLoadError(
            f"No YAML scenarios found in directory: {scenario_directory}"
        )

    scenarios = tuple(load_scenario(path) for path in paths)
    scenario_ids = tuple(scenario.scenario_id for scenario in scenarios)
    if len(scenario_ids) != len(set(scenario_ids)):
        raise ScenarioLoadError("Scenario IDs must be unique across files")
    return scenarios
