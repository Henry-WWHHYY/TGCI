"""Command-line entry point for saved-suite analysis."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from analysis.conditions import CONDITION_LABELS, condition_name
from analysis.engine import analyze_suite
from analysis.protocol import DEFAULT_PROTOCOL_PATH


def build_parser() -> argparse.ArgumentParser:
    """Build the side-effect-free argument parser."""

    parser = argparse.ArgumentParser(
        prog="python -m analysis",
        description=(
            "Analyze one saved TG-CI suite. This command never launches "
            "experiment runs or reads raw model I/O."
        ),
    )
    parser.add_argument("--suite-manifest", type=Path, required=True)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("results/analysis"),
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=DEFAULT_PROTOCOL_PATH,
    )
    parser.add_argument("--benchmark-directory", type=Path)
    parser.add_argument(
        "--conditions",
        nargs="+",
        type=condition_name,
        choices=tuple(CONDITION_LABELS),
        metavar="CONDITION",
        help=(
            "One or more quoted labels (or their saved IDs): "
            + ", ".join(CONDITION_LABELS.values())
            + ". Default: all five supported conditions present in the suite."
        ),
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Write tables/report only; intended for diagnostics.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Analyze saved artifacts and print the validated result record."""

    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        result = analyze_suite(
            args.suite_manifest,
            args.artifact_root,
            conditions=args.conditions,
            output_root=args.output_root,
            protocol_path=args.protocol,
            benchmark_directory=args.benchmark_directory,
            make_plots=not args.no_plots,
        )
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(result.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
