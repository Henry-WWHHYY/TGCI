"""The two analysis entry points accept only the five public conditions."""

import pytest

from analysis.conditions import CONDITION_LABELS, condition_name, select_conditions
from analysis.multi_suite import build_parser as multi_parser
from analysis.run_analysis import build_parser as single_parser


@pytest.mark.parametrize("name, label", CONDITION_LABELS.items())
def test_labels_and_saved_ids_map_to_the_same_condition(name, label):
    assert condition_name(name) == condition_name(label) == name


@pytest.mark.parametrize("builder", [single_parser, multi_parser])
@pytest.mark.parametrize("use_labels", [False, True])
def test_analysis_cli_accepts_combinations_and_preserves_existing_paths(
    builder, use_labels
):
    inputs = (
        ["--suite-manifest", "saved/manifest.json", "--artifact-root", "saved"]
        if builder is single_parser
        else ["--results-root", "saved"]
    )
    values = list(CONDITION_LABELS.values() if use_labels else CONDITION_LABELS)
    args = builder().parse_args([*inputs, "--conditions", *values, "--no-plots"])
    assert args.conditions == list(CONDITION_LABELS)
    assert args.no_plots


@pytest.mark.parametrize("builder", [single_parser, multi_parser])
@pytest.mark.parametrize(
    "arguments",
    [
        ["--conditions", "b1_local_ci"],
        ["--conditions", "tgci_fixed_k3_gate"],
        ["--conditions", "tgci_fixed_full_gate"],
        ["--conditions", "tgci_adaptive_kmax3_gate"],
        ["--tgci-setting", "fixed", "gate", "4"],
    ],
)
def test_other_conditions_and_setting_flag_are_rejected(builder, arguments):
    inputs = (
        ["--suite-manifest", "saved/manifest.json", "--artifact-root", "saved"]
        if builder is single_parser
        else ["--results-root", "saved"]
    )
    with pytest.raises(SystemExit) as error:
        builder().parse_args([*inputs, *arguments])
    assert error.value.code == 2


def test_default_selection_uses_only_supported_conditions_present_in_inputs():
    assert select_conditions(
        ["b1_local_ci", "tgci_fixed_k3_gate", "b2_historical_ci", "b0_unprotected"]
    ) == ("b0_unprotected", "b2_historical_ci")
    assert select_conditions(
        CONDITION_LABELS, ["TG-CI Full-Scope", "No Protection", "b0_unprotected"]
    ) == ("b0_unprotected", "tgci_fixed_k4_gate")


@pytest.mark.parametrize("requested", [[], ["TG-CI Full-Scope"], ["b1_local_ci"]])
def test_empty_unsupported_or_absent_explicit_selection_is_not_silently_ignored(
    requested,
):
    with pytest.raises(ValueError, match="unknown|empty"):
        select_conditions(["b0_unprotected"], requested)


def test_archive_with_no_supported_conditions_is_rejected():
    with pytest.raises(ValueError, match="empty"):
        select_conditions(["b1_local_ci", "tgci_fixed_k3_gate"])
