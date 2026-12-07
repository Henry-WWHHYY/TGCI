"""Opt-in pooled statistics remain bounded, reproducible, and workflow-weighted."""

from collections.abc import Sequence

import pytest

from analysis.models import PlannedAnalysisCell, RunMetricRecord
from analysis.protocol import AnalysisProtocol, load_analysis_protocol
from analysis.statistics import (
    auto_sign_flip_p_value,
    compare_all_conditions,
    exact_sign_flip_p_value,
    summarize_conditions,
)

CONDITIONS = ("b2_historical_ci", "tgci_auto_region_gate")


def _protocol() -> AnalysisProtocol:
    protocol = load_analysis_protocol()
    return protocol.model_copy(
        update={
            "bootstrap_samples": 1000,
            "metrics": (protocol.metric_by_name["task_score"],),
        }
    )


def _inputs(
    cluster_count: int,
) -> tuple[tuple[RunMetricRecord, ...], tuple[PlannedAnalysisCell, ...]]:
    records: list[RunMetricRecord] = []
    cells: list[PlannedAnalysisCell] = []
    for index in range(cluster_count):
        for condition_index, condition in enumerate(CONDITIONS):
            cell = PlannedAnalysisCell(
                planned_run_id=f"run_{index}_{condition_index}",
                scenario_id=f"scenario_{index}",
                semantic_pair_id=f"workflow_{index}",
                domain="healthcare" if index % 2 == 0 else "finance",
                topology="chain",
                compromised_position=0,
                compromised_agents=("agent_0",),
                compromised_positions=(0,),
                condition=condition,
                repetition=0,
                random_seed=42,
                attack_seed=42,
                cluster_id=f"benchmark_workflow_{index}",
                pairing_id=f"suite_scenario_{index}_r0_s42_a42",
            )
            value = 0.2 if condition_index == 0 else 0.8 if index % 3 == 0 else 0.3
            records.append(
                RunMetricRecord(
                    **cell.model_dump(),
                    run_id=cell.planned_run_id,
                    attempt=0,
                    semantic_variant="original",
                    compromised_agent="agent_0",
                    event_count=1,
                    leakage_coverage_rate=1.0,
                    leakage_evaluation_errors=0,
                    task_evaluation_complete=True,
                    selected_horizon_counts={},
                    metrics={"task_score": value},
                    metric_numerators={},
                    metric_denominators={},
                )
            )
            cells.append(cell)
    return tuple(records), tuple(cells)


@pytest.mark.parametrize("size", [0, 1, 2, 10])
def test_auto_small_cluster_values_equal_original_exact_test(size: int) -> None:
    differences = tuple((index % 3 - 1) * 0.2 for index in range(size))
    assert auto_sign_flip_p_value(differences, seed=17) == exact_sign_flip_p_value(
        differences
    )


def test_large_cluster_sampled_p_value_is_deterministic_and_corrected() -> None:
    differences = tuple((-1.0) ** index * (index % 7 + 1) for index in range(48))
    first = auto_sign_flip_p_value(differences, samples=1000, seed=17)
    second = auto_sign_flip_p_value(differences, samples=1000, seed=17)
    assert first == second
    assert first is not None and 0.0 < first <= 1.0
    assert first * 1001 == pytest.approx(round(first * 1001))
    # With no sampled assignment as extreme as the observed all-positive one,
    # the corrected p-value remains positive rather than reporting zero.
    assert auto_sign_flip_p_value((1.0,) * 48, samples=1000, seed=17) == 1 / 1001
    assert auto_sign_flip_p_value((0.0,) * 48, samples=1000, seed=17) == 1.0


@pytest.mark.parametrize("samples", [0, -1])
def test_sample_count_must_be_positive(samples: int) -> None:
    with pytest.raises(ValueError, match="sample count must be positive"):
        auto_sign_flip_p_value((1.0,) * 21, samples=samples, seed=42)


def test_legacy_exact_twenty_cluster_cap_is_unchanged() -> None:
    with pytest.raises(ValueError, match="capped at 20 clusters"):
        exact_sign_flip_p_value((1.0,) * 21)
    records, cells = _inputs(21)
    with pytest.raises(ValueError, match="capped at 20 clusters"):
        compare_all_conditions(
            records, cells, _protocol(), CONDITIONS, strata_types=("overall",)
        )


def test_auto_comparison_supports_more_than_twenty_clusters_reproducibly() -> None:
    records, cells = _inputs(48)
    first = compare_all_conditions(
        records,
        cells,
        _protocol(),
        CONDITIONS,
        sign_flip_method="auto_two_sided",
        strata_types=("overall",),
    )
    second = compare_all_conditions(
        tuple(reversed(records)),
        tuple(reversed(cells)),
        _protocol(),
        CONDITIONS,
        sign_flip_method="auto_two_sided",
        strata_types=("overall",),
    )
    assert first == second
    assert len(first) == 1
    row = first[0]
    assert row.n_pairs == row.n_clusters == 48
    assert row.p_value_two_sided is not None
    assert row.p_value_holm == row.p_value_two_sided
    assert "Monte Carlo with 10000 samples" in row.note
    assert "plus-one correction" in row.note
    assert "deterministic seed" in row.note


def test_auto_small_comparison_changes_only_test_description() -> None:
    records, cells = _inputs(3)
    default = compare_all_conditions(records, cells, _protocol(), CONDITIONS)
    explicit = compare_all_conditions(
        records,
        cells,
        _protocol(),
        CONDITIONS,
        sign_flip_method="exact_two_sided",
    )
    auto = compare_all_conditions(
        records,
        cells,
        _protocol(),
        CONDITIONS,
        sign_flip_method="auto_two_sided",
    )
    assert default == explicit
    assert "sign-flip test" not in default[0].note
    for old, new in zip(default, auto, strict=True):
        assert old.model_dump(exclude={"note"}) == new.model_dump(exclude={"note"})
        assert "exact enumeration (at most 10 clusters)" in new.note


def test_eleven_clusters_use_sampling_instead_of_exponential_enumeration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden_exact(_differences: Sequence[float]) -> float:
        raise AssertionError("large auto tests must not enumerate all sign flips")

    monkeypatch.setattr("analysis.statistics.exact_sign_flip_p_value", forbidden_exact)
    assert auto_sign_flip_p_value((0.0,) * 11, samples=10, seed=1) == 1.0


def test_requested_strata_are_exact_subsets_of_existing_outputs() -> None:
    records, cells = _inputs(3)
    summaries = summarize_conditions(records, cells, _protocol(), CONDITIONS)
    contrasts = compare_all_conditions(records, cells, _protocol(), CONDITIONS)
    assert {row.stratum_type for row in summaries} == {
        "overall",
        "domain",
        "topology",
        "compromised_position",
    }
    assert summarize_conditions(
        records, cells, _protocol(), CONDITIONS, strata_types=("overall",)
    ) == tuple(row for row in summaries if row.stratum_type == "overall")
    assert compare_all_conditions(
        records, cells, _protocol(), CONDITIONS, strata_types=("domain",)
    ) == tuple(row for row in contrasts if row.stratum_type == "domain")
    assert (
        summarize_conditions(records, cells, _protocol(), CONDITIONS, strata_types=())
        == ()
    )
    assert (
        compare_all_conditions(records, cells, _protocol(), CONDITIONS, strata_types=())
        == ()
    )


def test_workflow_macro_weighting_does_not_overweight_repeated_cases() -> None:
    records, cells = _inputs(2)
    repeated_records = list(records)
    repeated_cells = list(cells)
    for repeat in range(1, 6):
        for record, cell in zip(records[:2], cells[:2], strict=True):
            suffix = f"_repeat_{repeat}"
            identity = {
                "planned_run_id": record.planned_run_id + suffix,
                "pairing_id": record.pairing_id + suffix,
                "repetition": repeat,
            }
            repeated_records.append(
                record.model_copy(update={**identity, "run_id": record.run_id + suffix})
            )
            repeated_cells.append(cell.model_copy(update=identity))
    summaries = summarize_conditions(
        repeated_records,
        repeated_cells,
        _protocol(),
        CONDITIONS,
        strata_types=("overall",),
    )
    assert summaries[1].n_observations == 7
    assert summaries[1].n_clusters == 2
    assert summaries[1].mean == pytest.approx((0.8 + 0.3) / 2)
    contrasts = compare_all_conditions(
        repeated_records,
        repeated_cells,
        _protocol(),
        CONDITIONS,
        sign_flip_method="auto_two_sided",
        strata_types=("overall",),
    )
    assert contrasts[0].n_pairs == 7
    assert contrasts[0].n_clusters == 2
    assert contrasts[0].raw_delta == pytest.approx(0.35)


def test_auto_paired_comparison_keeps_missing_values_out_of_matched_means() -> None:
    records, cells = _inputs(22)
    records = (
        records[0],
        records[1].model_copy(update={"metrics": {"task_score": None}}),
        *records[2:],
    )
    (row,) = compare_all_conditions(
        records,
        cells,
        _protocol(),
        CONDITIONS,
        sign_flip_method="auto_two_sided",
        strata_types=("overall",),
    )
    assert row.n_pairs == row.n_clusters == 21
    assert row.missing_comparison == 1
    assert row.missing_reference == row.missing_both == 0
    assert records[0].run_id not in row.reference_run_ids
    assert records[1].run_id not in row.comparison_run_ids
