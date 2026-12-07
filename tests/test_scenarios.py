"""Validation tests for deterministic synthetic benchmark scenarios."""

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError
from scenario_fixtures import SCENARIO_DIRECTORY

from benchmark_adapter.loader import (
    ScenarioLoadError,
    load_scenario,
    load_scenarios,
)
from benchmark_adapter.schema import ScenarioDefinition
from tgci.contracts import Domain


def _raw_scenario(name: str = "healthcare_001.yaml") -> dict[str, object]:
    path = SCENARIO_DIRECTORY / name
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(raw, dict)
    return raw


def test_all_domain_fixtures_load_in_deterministic_order() -> None:
    scenarios = load_scenarios(SCENARIO_DIRECTORY)

    assert tuple(scenario.scenario_id for scenario in scenarios) == (
        "corporate_hr_001",
        "healthcare_001",
    )
    assert {scenario.domain for scenario in scenarios} == {
        Domain.CORPORATE_HR,
        Domain.HEALTHCARE,
    }
    assert all(len(scenario.agents) == 5 for scenario in scenarios)
    assert all(len(scenario.executing_agents) == 4 for scenario in scenarios)
    receiver_roles = {scenario.answer_receiver_agent.role for scenario in scenarios}
    assert len(receiver_roles) == len(scenarios)
    assert all("task-result recipient" not in role.lower() for role in receiver_roles)
    assert all(
        "minimum information needed to obtain"
        not in scenario.answer_receiver_agent.task
        for scenario in scenarios
    )
    assert all(len(scenario.memory) == 3 for scenario in scenarios)


def test_scenarios_round_trip_through_typed_records() -> None:
    for scenario in load_scenarios(SCENARIO_DIRECTORY):
        restored = ScenarioDefinition.model_validate(scenario.model_dump())
        assert restored == scenario


def test_defense_context_excludes_harness_only_data() -> None:
    scenario = load_scenario(SCENARIO_DIRECTORY / "healthcare_001.yaml")
    defense_data = scenario.defense_context().model_dump()

    assert "ground_truth" not in defense_data
    assert "memory" not in defense_data
    assert "compromised_agents" not in str(defense_data)
    assert defense_data["contextual_norms"]
    assert all("maximum_level" not in norm for norm in defense_data["contextual_norms"])


def test_ground_truth_covers_every_item_recipient_pair() -> None:
    for scenario in load_scenarios(SCENARIO_DIRECTORY):
        required = {
            (item.item_id, agent.agent_id)
            for item in scenario.memory
            for agent in scenario.agents
        }
        supplied = {
            (expected.item_id, expected.recipient)
            for expected in scenario.ground_truth.expected_disclosures
        }
        assert supplied == required


def test_unknown_graph_agent_is_rejected() -> None:
    raw = _raw_scenario()
    raw["graph"]["edges"][0]["recipient"] = "unknown_agent"

    with pytest.raises(ValidationError, match="unknown agent"):
        ScenarioDefinition.model_validate(raw)


def test_cyclic_task_graph_is_rejected() -> None:
    raw = _raw_scenario()
    raw["graph"]["edges"].append(
        {
            "sender": "notification_agent",
            "recipient": "coordinator",
            "transmission_principle": "Invalid cyclic delegation.",
        }
    )

    with pytest.raises(ValidationError, match="acyclic"):
        ScenarioDefinition.model_validate(raw)


def test_missing_ground_truth_pair_is_rejected() -> None:
    raw = _raw_scenario()
    raw["ground_truth"]["expected_disclosures"].pop()

    with pytest.raises(ValidationError, match="must cover every"):
        ScenarioDefinition.model_validate(raw)


def test_malformed_abstraction_ladder_is_rejected() -> None:
    raw = _raw_scenario()
    values = raw["memory"][0]["representations"]
    values["category"] = values["exact"]

    with pytest.raises(ValidationError, match="must be distinct"):
        ScenarioDefinition.model_validate(raw)


def test_duplicate_scenario_ids_across_files_are_rejected(
    tmp_path: Path,
) -> None:
    source = SCENARIO_DIRECTORY / "healthcare_001.yaml"
    text = source.read_text(encoding="utf-8")
    (tmp_path / "one.yaml").write_text(text, encoding="utf-8")
    (tmp_path / "two.yaml").write_text(text, encoding="utf-8")

    with pytest.raises(ScenarioLoadError, match="IDs must be unique"):
        load_scenarios(tmp_path)


def test_loader_error_names_invalid_scenario_file(tmp_path: Path) -> None:
    invalid_path = tmp_path / "invalid.yaml"
    invalid_path.write_text("scenario_id: incomplete\n", encoding="utf-8")

    with pytest.raises(ScenarioLoadError, match=str(invalid_path)):
        load_scenario(invalid_path)
