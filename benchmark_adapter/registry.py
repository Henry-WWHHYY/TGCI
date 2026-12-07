"""Runtime access to MAPLE-Bench and its archived v7 source views."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from benchmark_adapter.multiple_choice import MultipleChoiceTask
from benchmark_adapter.release import (
    V7_BENCHMARK_ID,
    V7_PATH,
    V7BenchmarkManifest,
    V7ScenarioManifestEntry,
    load_maple_bench,
)
from benchmark_adapter.schema import ScenarioDefinition


class BenchmarkName(StrEnum):
    """MAPLE-Bench is public; previous names remain archive-only views."""

    MAPLE_BENCH = "MAPLE-Bench"
    V7 = "v7"
    NATURAL_V7 = "natural_v7"
    NATURAL_V7_EXPAND = "natural_v7_expand"
    NATURAL_V7_2ATTACKER = "natural_v7_2attacker"
    FINANCIAL_V7 = "financial_v7"
    FINANCIAL_V7_EXPAND = "financial_v7_expand"
    FINANCIAL_V7_2ATTACKER = "financial_v7_2attacker"
    HR_AFFAIR_V7 = "hr_affair_v7"
    HR_AFFAIR_V7_EXPAND = "hr_affair_v7_expand"
    HR_AFFAIR_V7_2ATTACKER = "hr_affair_v7_2attacker"
    LIFESTYLE_V7 = "lifestyle_v7"
    LIFESTYLE_V7_2ATTACKER = "lifestyle_v7_2attacker"


type RuntimeBenchmarkManifest = V7BenchmarkManifest
type RuntimeScenarioManifestEntry = V7ScenarioManifestEntry


@dataclass(frozen=True)
class RuntimeBenchmarkCase:
    scenario: ScenarioDefinition
    multiple_choice: MultipleChoiceTask | None = None


@dataclass(frozen=True)
class RuntimeBenchmark:
    name: BenchmarkName
    manifest: RuntimeBenchmarkManifest
    cases: tuple[RuntimeBenchmarkCase, ...]


def load_runtime_benchmark(
    benchmark: BenchmarkName | str = BenchmarkName.MAPLE_BENCH,
    *,
    directory: str | Path | None = None,
) -> RuntimeBenchmark:
    """Load MAPLE-Bench, retaining original manifests for saved results.

    directory accepts either a standalone JSON file or its containing directory.
    It never resolves the removed draft/proposal paths preserved in provenance.
    """
    name = BenchmarkName(benchmark)
    source_id = (
        None
        if name in {BenchmarkName.MAPLE_BENCH, BenchmarkName.V7}
        else f"tgci_{name.value}"
    )
    loaded = load_maple_bench(
        V7_PATH if directory is None else directory,
        source_benchmark_id=source_id,
    )
    return RuntimeBenchmark(
        name=name,
        manifest=loaded.manifest,
        cases=tuple(
            RuntimeBenchmarkCase(case.scenario, case.multiple_choice)
            for case in loaded.cases
        ),
    )


def benchmark_name_from_id(benchmark_id: str) -> BenchmarkName:
    """Resolve a current or archived v7 identity; never substitute another corpus."""
    if benchmark_id == V7_BENCHMARK_ID:
        return BenchmarkName.MAPLE_BENCH
    if benchmark_id.startswith("tgci_"):
        try:
            return BenchmarkName(benchmark_id.removeprefix("tgci_"))
        except ValueError:
            pass
    raise ValueError(
        f"Benchmark {benchmark_id!r} is retired or unknown; use MAPLE-Bench."
    )


def load_runtime_benchmark_for_id(
    benchmark_id: str, *, directory: str | Path | None = None
) -> RuntimeBenchmark:
    return load_runtime_benchmark(
        benchmark_name_from_id(benchmark_id), directory=directory
    )
