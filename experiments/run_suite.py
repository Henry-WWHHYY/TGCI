"""CLI for byte-stable dry-run planning and explicitly authorized execution."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from analysis.conditions import CONDITION_LABELS, condition_name
from benchmark_adapter.gate_calibration import CALIBRATION_PATH as GATE_CALIBRATION_PATH
from benchmark_adapter.outcome_calibration import (
    CALIBRATION_PATH as OUTCOME_CALIBRATION_PATH,
)
from benchmark_adapter.registry import BenchmarkName, load_runtime_benchmark
from experiments.components import (
    live_local_dependencies,
    offline_dependencies,
)
from experiments.runner import execute_suite
from experiments.suite import (
    ReviewAttestation,
    SuiteSize,
    benchmark_digest,
    plan_suite,
    require_live_attestations,
    write_suite_manifest,
)
from tgci.config import DEFAULT_CONFIG_PATH, PROJECT_ROOT, load_experiment_config


def _positive_repeat(value: str) -> int:
    try:
        repeat = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("--repeat must be a positive integer") from exc
    if repeat < 1:
        raise argparse.ArgumentTypeError("--repeat must be a positive integer")
    return repeat


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "size", choices=[SuiteSize.SMOKE.value, SuiteSize.EXPERIMENT.value]
    )
    parser.add_argument(
        "--repeat",
        type=_positive_repeat,
        default=1,
        help=(
            "Repeat each selected experiment case per condition (default: 1). "
            "Repetition i uses the configured base seed + i, starting at 0. "
            "Smoke only supports 1."
        ),
    )
    parser.add_argument(
        "--benchmark",
        choices=[BenchmarkName.MAPLE_BENCH.value],
        default=BenchmarkName.MAPLE_BENCH.value,
        help="Standalone reviewed benchmark to plan and execute.",
    )
    parser.add_argument(
        "--benchmark-file",
        type=Path,
        help="Portable JSON file; defaults to maple_bench/MAPLE-Bench.json.",
    )
    parser.add_argument(
        "--domains",
        nargs="+",
        choices=[
            "healthcare",
            "finance",
            "corporate_hr",
            "lifestyle",
            "financial",
            "hr_affair",
        ],
        help="Select MAPLE-Bench domains; omitted means all four domains.",
    )
    parser.add_argument(
        "--attacker-counts",
        nargs="+",
        type=int,
        choices=[1, 2],
        help="Select the benchmark's fixed attacker assignments; omitted means both.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Experiment configuration variant to plan and execute.",
    )
    parser.add_argument(
        "--artifact-root",
        type=Path,
        default=Path("results"),
        help="Project-relative artifact directory.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Optional explicit suite-manifest path.",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Execute after planning. Without this flag no model is loaded.",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Use configured live providers and pinned local models.",
    )
    parser.add_argument(
        "--attestation-dir",
        type=Path,
        default=None,
        help="Directory containing digest-bound human review attestations.",
    )
    parser.add_argument(
        "--conditions",
        nargs="+",
        type=condition_name,
        choices=tuple(CONDITION_LABELS),
        default=list(CONDITION_LABELS),
        metavar="CONDITION",
        help=(
            "Run one or more supported conditions (default: all five). "
            "Accepts canonical IDs or quoted labels: "
            + ", ".join(CONDITION_LABELS.values())
            + "."
        ),
    )
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument(
        "--retry-failed",
        action="store_true",
        help="Create or resume retained retry attempts for invalid artifacts.",
    )
    parser.add_argument(
        "--retry-incomplete-outcomes",
        action="store_true",
        help="Retry completed attempts that contain technical outcome omissions.",
    )
    return parser


def _file_digest(path: Path) -> str:
    return f"sha256:{hashlib.sha256(path.read_bytes()).hexdigest()}"


def _load_attestations(directory: Path | None) -> tuple[ReviewAttestation, ...]:
    if directory is None:
        return ()
    return tuple(
        ReviewAttestation.model_validate_json(path.read_text(encoding="utf-8"))
        for path in sorted(directory.glob("*.json"))
    )


def _expected_review_digests(
    benchmark_name: BenchmarkName = BenchmarkName.MAPLE_BENCH,
    *,
    benchmark_directory: Path | None = None,
) -> dict[str, str]:
    benchmark = load_runtime_benchmark(benchmark_name, directory=benchmark_directory)
    digests = {
        "gate_calibration_labels": _file_digest(GATE_CALIBRATION_PATH),
        "outcome_calibration_labels": _file_digest(OUTCOME_CALIBRATION_PATH),
    }
    digests["benchmark_hidden_labels"] = benchmark_digest(benchmark.manifest)
    return digests


def main() -> int:
    parser = _parser()
    args = parser.parse_args()
    size = SuiteSize(args.size)
    if size is SuiteSize.SMOKE and args.repeat != 1:
        parser.error("smoke requires --repeat 1; use experiment for repeated runs")
    benchmark_name = BenchmarkName(args.benchmark)
    config = load_experiment_config(args.config)
    try:
        manifest = plan_suite(
            size,
            config,
            condition_names=args.conditions,
            benchmark_name=benchmark_name,
            benchmark_directory=args.benchmark_file,
            domains=args.domains,
            attacker_counts=args.attacker_counts,
            repetitions=args.repeat,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    manifest_path = args.manifest or (
        args.artifact_root / "suites" / manifest.suite_id / "manifest.json"
    )
    write_suite_manifest(manifest_path, manifest)
    benchmark = load_runtime_benchmark(benchmark_name, directory=args.benchmark_file)
    selected_ids = {run.scenario_id for run in manifest.runs}
    profiles = sorted({run.adversary_profile_id for run in manifest.runs})
    output: dict[str, object] = {
        "suite_id": manifest.suite_id,
        "size": size.value,
        "benchmark": benchmark_name.value,
        "benchmark_file": str(args.benchmark_file) if args.benchmark_file else None,
        "benchmark_label_status": getattr(
            benchmark.manifest, "label_status", "frozen_manifest"
        ),
        "run_count": len(manifest.runs),
        "scenario_count": len(selected_ids),
        "domains": sorted(
            {
                entry.domain.value
                for entry in benchmark.manifest.scenarios
                if entry.scenario_id in selected_ids
            }
        ),
        "attacker_counts": sorted(
            {run.compromised_agent_count for run in manifest.runs}
        ),
        "condition_count": len(manifest.condition_names),
        "conditions": list(manifest.condition_names),
        "repetitions": manifest.repetitions,
        "manifest": str(manifest_path),
        "config": str(args.config),
        "judge_variant": manifest.judge_variant,
        "adversary_profile_id": profiles[0] if len(profiles) == 1 else None,
        "adversary_profile_ids": profiles,
        "adversary_disclosure_mode": manifest.runs[0].adversary_disclosure_mode,
        "worst_case_model_calls": (
            len(manifest.runs) * config.experiment.max_model_calls
        ),
        "models_loaded": False,
    }
    expected_review_digests = (
        {}
        if size is SuiteSize.SMOKE
        else _expected_review_digests(
            benchmark_name, benchmark_directory=args.benchmark_file
        )
    )
    if expected_review_digests:
        output["required_review_attestations"] = expected_review_digests
    if not args.execute:
        print(json.dumps(output, indent=2, sort_keys=True))
        return 0

    if size is not SuiteSize.SMOKE and not args.live:
        raise SystemExit("experiment execution requires --live")
    if size is not SuiteSize.SMOKE:
        attestation_dir = args.attestation_dir
        if attestation_dir is None and benchmark_name is BenchmarkName.MAPLE_BENCH:
            attestation_dir = PROJECT_ROOT / "review_attestations" / "MAPLE-Bench"
        require_live_attestations(
            size,
            expected_digests=expected_review_digests,
            attestations=_load_attestations(attestation_dir),
        )

    dependencies = (
        live_local_dependencies(config) if args.live else offline_dependencies()
    )
    report = execute_suite(
        manifest,
        artifact_root=args.artifact_root,
        config=config,
        dependencies=dependencies,
        benchmark_directory=args.benchmark_file,
        fail_fast=args.fail_fast,
        retry_failed=args.retry_failed,
        retry_incomplete_outcomes=args.retry_incomplete_outcomes,
    )
    output["models_loaded"] = args.live
    output["execution"] = report.model_dump(mode="json")
    print(json.dumps(output, indent=2, sort_keys=True))
    return 1 if report.failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
