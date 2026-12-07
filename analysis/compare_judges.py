"""Paired cross-suite comparison for otherwise-identical CI-judge variants."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from analysis.artifacts import (
    AnalysisArtifactError,
    load_run_metrics,
    require_consistent_authorization_policy,
)
from analysis.protocol import DEFAULT_PROTOCOL_PATH, load_analysis_protocol
from analysis.statistics import compare_all_conditions
from experiments.suite import digest_json


def compare_judge_suites(
    suite_inputs: Sequence[tuple[str | Path, str | Path]],
    *,
    output_root: str | Path = "results/analysis/judge_comparisons",
    protocol_path: str | Path = DEFAULT_PROTOCOL_PATH,
    benchmark_directory: str | Path | None = None,
) -> Path:
    """Compare matched conditions across suites that differ only in judge config."""

    if len(suite_inputs) < 2:
        raise ValueError("judge comparison requires at least two suites")
    protocol = load_analysis_protocol(protocol_path)
    loaded = [
        (
            load_run_metrics(manifest, artifacts, protocol)
            if benchmark_directory is None
            else load_run_metrics(
                manifest,
                artifacts,
                protocol,
                benchmark_directory=benchmark_directory,
            )
        )
        for manifest, artifacts in suite_inputs
    ]
    require_consistent_authorization_policy(
        record for item in loaded for record in item[3]
    )
    suites = [item[0] for item in loaded]
    adversary_profiles = sorted({run.adversary_profile_id for run in suites[0].runs})
    adversary_profile = adversary_profiles[0] if len(adversary_profiles) == 1 else None
    if any(
        sorted({run.adversary_profile_id for run in suite.runs}) != adversary_profiles
        for suite in suites[1:]
    ):
        raise AnalysisArtifactError(
            "judge suites use different adversary profiles; compare runs using "
            "the same attack version (rescoring cannot change attack behavior)"
        )
    disclosure_mode = suites[0].runs[0].adversary_disclosure_mode
    if any(
        suite.runs[0].adversary_disclosure_mode != disclosure_mode
        for suite in suites[1:]
    ):
        raise AnalysisArtifactError(
            "judge suites use different adversary disclosure modes; compare runs "
            "using the same exact/paraphrase selection"
        )
    variants = tuple(suite.judge_variant for suite in suites)
    if any(variant is None for variant in variants):
        raise AnalysisArtifactError(
            "all suites need judge_variant metadata; re-plan with the current runner"
        )
    typed_variants = tuple(str(variant) for variant in variants)
    if len(set(typed_variants)) != len(typed_variants):
        raise AnalysisArtifactError("judge variants must be unique across suites")

    reference = suites[0]
    reference_assignments = {
        (run.scenario_id, run.repetition, run.condition.name): (
            run.compromised_agent_count,
            run.adversary_profile_id,
        )
        for run in reference.runs
    }
    expected_non_judge = reference.non_judge_config_digest
    if expected_non_judge is None:
        raise AnalysisArtifactError("suite lacks non_judge_config_digest metadata")
    for suite in suites[1:]:
        if suite.size != reference.size:
            raise AnalysisArtifactError("judge suites use different suite sizes")
        if suite.benchmark_digest != reference.benchmark_digest:
            raise AnalysisArtifactError("judge suites use different benchmarks")
        if suite.condition_names != reference.condition_names:
            raise AnalysisArtifactError("judge suites use different condition settings")
        if suite.repetitions != reference.repetitions:
            raise AnalysisArtifactError("judge suites use different repetition counts")
        if suite.base_seed != reference.base_seed:
            raise AnalysisArtifactError("judge suites use different base seeds")
        if suite.non_judge_config_digest != expected_non_judge:
            raise AnalysisArtifactError(
                "judge suites differ outside tgci_judge_model/judge_runtime"
            )
        assignments = {
            (run.scenario_id, run.repetition, run.condition.name): (
                run.compromised_agent_count,
                run.adversary_profile_id,
            )
            for run in suite.runs
        }
        if assignments != reference_assignments:
            raise AnalysisArtifactError(
                "judge suites use different per-scenario adversary assignments"
            )

    scientific_cells = [
        tuple(
            sorted(
                (
                    cell.scenario_id,
                    cell.semantic_pair_id,
                    cell.domain,
                    cell.topology,
                    cell.compromised_position,
                    cell.compromised_agents,
                    cell.compromised_positions,
                    cell.condition,
                    cell.repetition,
                    cell.random_seed,
                    cell.attack_seed,
                    cell.cluster_id,
                    cell.pairing_id,
                )
                for cell in item[2]
            )
        )
        for item in loaded
    ]
    if any(cells != scientific_cells[0] for cells in scientific_cells[1:]):
        raise AnalysisArtifactError("judge suites do not have the same paired cells")

    output_rows: list[dict[str, Any]] = []
    for condition in reference.condition_names:
        combined_records = tuple(
            record.model_copy(update={"condition": variant})
            for variant, item in zip(typed_variants, loaded, strict=True)
            for record in item[3]
            if record.condition == condition
        )
        combined_cells = tuple(
            cell.model_copy(update={"condition": variant})
            for variant, item in zip(typed_variants, loaded, strict=True)
            for cell in item[2]
            if cell.condition == condition
        )
        contrasts = compare_all_conditions(
            combined_records,
            combined_cells,
            protocol,
            typed_variants,
        )
        for contrast in contrasts:
            row = contrast.model_dump(mode="json")
            row["condition"] = condition
            row["reference_judge_variant"] = row.pop("reference_condition")
            row["comparison_judge_variant"] = row.pop("comparison_condition")
            output_rows.append(row)

    protocol_digest = digest_json(protocol.model_dump(mode="json"))
    suite_digests = tuple(
        digest_json(suite.model_dump(mode="json")) for suite in suites
    )
    identity = digest_json(
        {
            "protocol_digest": protocol_digest,
            "suite_digests": list(suite_digests),
        }
    ).removeprefix("sha256:")
    destination = Path(output_root) / f"judge_comparison_{identity[:16]}"
    if destination.exists():
        raise FileExistsError(
            "judge comparison already exists and will not be overwritten: "
            f"{destination}"
        )
    destination.mkdir(parents=True)

    variant_rows: list[dict[str, Any]] = []
    for suite, suite_digest in zip(suites, suite_digests, strict=True):
        judge = suite.model_variants["tgci_judge"]
        variant_rows.append(
            {
                "judge_variant": suite.judge_variant,
                "provider": judge.provider,
                "model": judge.model,
                "revision": judge.revision,
                "suite_id": suite.suite_id,
                "suite_digest": suite_digest,
                "config_digest": suite.config_digest,
                "non_judge_config_digest": suite.non_judge_config_digest,
                "adversary_profile_id": adversary_profile,
                "adversary_profile_ids": ",".join(adversary_profiles),
                "adversary_disclosure_mode": suite.runs[0].adversary_disclosure_mode,
                "planned_runs": len(suite.runs),
            }
        )
    _write_rows(destination / "judge_variants.csv", variant_rows)
    _write_rows(destination / "judge_pairwise_contrasts.csv", output_rows)

    complete = sum(row["status"] == "complete" for row in output_rows)
    report = [
        f"# Paired CI-Judge Comparison: {destination.name}",
        "",
        "Suites were accepted only when their benchmark, condition matrix, seeds, "
        "planned cells, adversary profile/mode, and non-judge configuration "
        "digest matched.",
        "",
        f"- Judge variants: {len(typed_variants)}",
        f"- Adversary profiles: {', '.join(adversary_profiles)}",
        f"- Adversary disclosure mode: {disclosure_mode}",
        f"- Conditions: {len(reference.condition_names)}",
        f"- Pairwise contrast rows: {len(output_rows)}",
        f"- Complete paired rows: {complete}",
        "- Decision policy: researcher interprets comparable estimates; no practical "
        "threshold is applied.",
        "",
        "Raw delta is comparison judge minus reference judge. Benefit delta follows "
        "the frozen metric direction and remains blank for neutral metrics.",
        "",
    ]
    (destination / "report.md").write_text(
        "\n".join(report),
        encoding="utf-8",
        newline="\n",
    )
    artifact_names = (
        "judge_variants.csv",
        "judge_pairwise_contrasts.csv",
        "report.md",
    )
    manifest = {
        "schema_version": 1,
        "comparison_id": destination.name,
        "protocol_id": protocol.protocol_id,
        "protocol_digest": protocol_digest,
        "benchmark_digest": reference.benchmark_digest,
        "non_judge_config_digest": expected_non_judge,
        "adversary_profile_id": adversary_profile,
        "adversary_profile_ids": adversary_profiles,
        "adversary_disclosure_mode": disclosure_mode,
        "judge_variants": list(typed_variants),
        "conditions": list(reference.condition_names),
        "suite_digests": list(suite_digests),
        "artifacts": [
            {
                "relative_path": name,
                "sha256": _sha256(destination / name),
            }
            for name in artifact_names
        ],
    }
    (destination / "comparison_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return destination


def _write_rows(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: (
                        json.dumps(value, sort_keys=True, separators=(",", ":"))
                        if isinstance(value, (dict, list, tuple))
                        else ""
                        if value is None
                        else value
                    )
                    for key, value in row.items()
                }
            )


def _sha256(path: Path) -> str:
    return f"sha256:{hashlib.sha256(path.read_bytes()).hexdigest()}"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--suite",
        nargs=2,
        action="append",
        required=True,
        metavar=("MANIFEST", "ARTIFACT_ROOT"),
        help="Suite manifest and its trace artifact root; repeat at least twice.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("results/analysis/judge_comparisons"),
    )
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL_PATH)
    parser.add_argument("--benchmark-directory", type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if len(args.suite) < 2:
        raise SystemExit("--suite must be repeated at least twice")
    destination = compare_judge_suites(
        tuple((Path(manifest), Path(root)) for manifest, root in args.suite),
        output_root=args.output_root,
        protocol_path=args.protocol,
        benchmark_directory=args.benchmark_directory,
    )
    print(json.dumps({"output_directory": str(destination)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
