"""Validate the standalone reviewed MAPLE-Bench without loading any models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from benchmark_adapter.release import V7_PATH, V7LoadError, validate_maple_bench


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-file", type=Path, default=V7_PATH)
    parser.add_argument("--include-routes", action="store_true")
    args = parser.parse_args()
    try:
        report = validate_maple_bench(
            args.benchmark_file, include_routes=args.include_routes
        )
    except V7LoadError as exc:
        parser.error(str(exc))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
