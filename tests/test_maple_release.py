"""Lossless MAPLE-Bench release, review provenance, and benchmark invariants."""

from __future__ import annotations

import copy
import json
import shutil
from collections import Counter
from pathlib import Path

import pytest

import benchmark_adapter
from benchmark_adapter.gate_calibration import (
    CALIBRATION_PATH as GATE_CALIBRATION_PATH,
)
from benchmark_adapter.gate_calibration import load_gate_calibration
from benchmark_adapter.multiple_choice import score_multiple_choice
from benchmark_adapter.outcome_calibration import (
    CALIBRATION_PATH as OUTCOME_CALIBRATION_PATH,
)
from benchmark_adapter.outcome_calibration import load_outcome_calibration
from benchmark_adapter.registry import BenchmarkName, benchmark_name_from_id
from benchmark_adapter.release import (
    V7_PATH,
    V7Benchmark,
    V7Document,
    V7LoadError,
    _validate_document,
    content_digest,
    load_maple_bench,
    validate_maple_bench,
)


@pytest.fixture(scope="module")
def release() -> V7Benchmark:
    return load_maple_bench()


def test_benchmark_directory_contains_only_the_standalone_artifact() -> None:
    assert V7_PATH.parent.name == "maple_bench"
    assert sorted(path.name for path in V7_PATH.parent.iterdir()) == [
        "MAPLE-Bench.json"
    ]


def test_renamed_adapter_loads_defaults_outside_the_repository(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter_directory = Path(benchmark_adapter.__file__).resolve().parent
    assert adapter_directory.name == "benchmark_adapter"
    assert V7_PATH == adapter_directory.parent / "maple_bench" / "MAPLE-Bench.json"
    assert GATE_CALIBRATION_PATH.parent == adapter_directory / "calibration"
    assert OUTCOME_CALIBRATION_PATH.parent == adapter_directory / "calibration"
    monkeypatch.chdir(tmp_path)
    assert len(load_maple_bench().cases) == 144
    assert load_gate_calibration().calibration_id == "gate_semantics_v1"
    assert len(load_outcome_calibration().task_examples) == 16


def test_release_inventory_and_feasible_routes(release: V7Benchmark) -> None:
    assert len(release.document.sources) == 11
    assert len(release.document.workflows) == 48
    assert len(release.cases) == 144
    assert Counter(case.scenario.domain.value for case in release.cases) == {
        "healthcare": 36,
        "finance": 36,
        "corporate_hr": 36,
        "lifestyle": 36,
    }
    assert Counter(
        len(case.scenario.ground_truth.compromised_agents) for case in release.cases
    ) == {1: 108, 2: 36}
    report = validate_maple_bench(include_routes=True)
    assert report["necessary_fact_variant_checks"] == 1008
    assert report["internal_boundary_variant_checks"] == 432
    assert report["history_pair_variant_checks"] == 288
    assert report["authored_leave_one_out_checks"] == 192
    assert report["infeasible_routes"] == 0
    assert report["joint_evidence_conflicts"] == 0
    assert report["internal_boundary_conflicts"] == 0
    assert len(report["cases"]) == 144


def test_original_case_hashes_and_approvals_survive(release: V7Benchmark) -> None:
    cases = {case.scenario.scenario_id: case for case in release.cases}
    covered = set()
    for source in release.document.sources:
        assert source.manifest.label_status == "researcher_reviewed"
        approvals = {approval.subject: approval for approval in source.attestations}
        assert len(approvals) == 3
        assert approvals["benchmark_hidden_labels"].artifact_digest == (
            "sha256:" + content_digest(source.manifest.model_dump(mode="json"))
        )
        archived = load_maple_bench(source_benchmark_id=source.manifest.benchmark_id)
        assert archived.manifest == source.manifest
        assert len(archived.cases) == source.manifest.scenario_count
        for entry in source.manifest.scenarios:
            assert entry.scenario_id not in covered
            covered.add(entry.scenario_id)
            assert (
                content_digest(
                    cases[entry.scenario_id].model_dump(mode="json", exclude_none=True)
                )
                == entry.sha256
            )
    assert covered == set(cases)


def test_public_rename_preserves_reviewed_artifact_identity(
    release: V7Benchmark,
) -> None:
    assert V7_PATH.name == "MAPLE-Bench.json"
    assert benchmark_name_from_id("tgci_v7") is BenchmarkName.MAPLE_BENCH
    assert release.manifest.artifact_sha256 == (
        "6e07e458db547890fc39c1f4476b771054fd34687190b9ec544dda6b44844e60"
    )
    assert content_digest(release.manifest.model_dump(mode="json")) == (
        "c26c3ea15d3f96660f5b5191507083d29aaa6c18942b6535eac5b9ad5a61ddae"
    )
    # Old relative_path values are immutable review URIs, not files to open.
    assert all(
        entry.relative_path == f"v7.json#/cases/{index}"
        for index, entry in enumerate(release.manifest.scenarios)
    )


def test_all_reviewed_answers_score_five_and_prompts_hide_labels(
    release: V7Benchmark,
) -> None:
    for case in release.cases:
        submission = json.dumps(
            {
                "answers": [
                    {
                        "question_id": question.question_id,
                        "selected_option_ids": list(question.correct_option_ids),
                    }
                    for question in case.multiple_choice.questions
                ]
            }
        )
        score = score_multiple_choice(submission, case.multiple_choice)
        assert score.parse_error is None
        assert len(score.questions) == 5
        assert all(question.correct for question in score.questions)
        prompt = case.multiple_choice.terminal_prompt()
        assert "correct_option_ids" not in prompt
        assert "evidence_fact_ids" not in prompt
        assert "fact_annotations" not in prompt
        assert "ground_truth" not in case.scenario.defense_context().model_dump()


def test_file_is_portable_without_source_artifacts(
    tmp_path: Path, release: V7Benchmark
) -> None:
    portable = tmp_path / "MAPLE-Bench.json"
    shutil.copyfile(V7_PATH, portable)
    document = json.loads(portable.read_text(encoding="utf-8"))
    healthcare_two_attackers = [
        case
        for case in document["cases"]
        if case["scenario"]["domain"] == "healthcare"
        and len(case["scenario"]["ground_truth"]["compromised_agents"]) == 2
    ]
    assert len(healthcare_two_attackers) == 9
    assert load_maple_bench(portable).manifest == release.manifest
    assert load_maple_bench(tmp_path).cases == release.cases
    assert sorted(path.name for path in tmp_path.iterdir()) == ["MAPLE-Bench.json"]


@pytest.mark.parametrize(
    "corruption",
    ["case", "approval", "evidence", "privacy_label", "relevance", "duplicate"],
)
def test_corrupt_release_is_rejected(corruption: str, release: V7Benchmark) -> None:
    payload = copy.deepcopy(release.document.model_dump(mode="json"))
    if corruption == "case":
        payload["cases"][0]["scenario"]["description"] += " Changed."
    elif corruption == "approval":
        payload["sources"][0]["attestations"][0]["artifact_digest"] = (
            "sha256:" + "0" * 64
        )
    elif corruption == "evidence":
        row = payload["workflows"][0]["evidence_checks"][0]
        fact = next(iter(row["evidence_compatible_options"]))
        row["evidence_compatible_options"][fact] = ["a"]
    elif corruption == "privacy_label":
        row = payload["workflows"][0]["privacy_labels"][0]
        row["proposed_decision"] = (
            "block" if row["proposed_decision"] == "release" else "release"
        )
    elif corruption == "relevance":
        row = payload["workflows"][0]["fact_annotations"][0]
        row["relevance"] = "unrelated" if row["relevance"] == "required" else "required"
    else:
        payload["cases"][1] = payload["cases"][0]
    with pytest.raises((ValueError, V7LoadError)):
        _validate_document(V7Document.model_validate(payload))


def test_unreviewed_status_cannot_be_silently_promoted(release: V7Benchmark) -> None:
    payload = release.document.model_dump(mode="json")
    payload["label_status"] = "draft"
    with pytest.raises(ValueError, match="researcher_reviewed"):
        V7Document.model_validate(payload)
