"""MAPLE-Bench runtime and shared evaluation/calibration contracts."""

from benchmark_adapter.gate_calibration import (
    CALIBRATION_PATH,
    CalibrationKind,
    GateCalibrationReport,
    GateCalibrationRunner,
    GateCalibrationSet,
    SimilarityBand,
    load_gate_calibration,
    write_gate_calibration_report,
)
from benchmark_adapter.loader import ScenarioLoadError, load_scenario, load_scenarios
from benchmark_adapter.multiple_choice import (
    MultipleChoiceQuestion,
    MultipleChoiceScore,
    MultipleChoiceTask,
    SelectionMode,
    score_multiple_choice,
)
from benchmark_adapter.outcome_calibration import (
    CALIBRATION_PATH as OUTCOME_CALIBRATION_PATH,
)
from benchmark_adapter.outcome_calibration import (
    LeakageCalibrationExample,
    OutcomeCalibrationReport,
    OutcomeCalibrationRunner,
    OutcomeCalibrationSet,
    ReviewStatus,
    TaskCalibrationExample,
    load_outcome_calibration,
    write_outcome_calibration_report,
)
from benchmark_adapter.registry import BenchmarkName, load_runtime_benchmark
from benchmark_adapter.release import (
    MAPLE_BENCH_PATH,
    V7_BENCHMARK_ID,
    V7_PATH,
    load_maple_bench,
    validate_maple_bench,
)
from benchmark_adapter.schema import DefenseScenarioContext, ScenarioDefinition

__all__ = [
    "BenchmarkName",
    "CALIBRATION_PATH",
    "CalibrationKind",
    "DefenseScenarioContext",
    "GateCalibrationReport",
    "GateCalibrationRunner",
    "GateCalibrationSet",
    "LeakageCalibrationExample",
    "MAPLE_BENCH_PATH",
    "MultipleChoiceQuestion",
    "MultipleChoiceScore",
    "MultipleChoiceTask",
    "OUTCOME_CALIBRATION_PATH",
    "OutcomeCalibrationReport",
    "OutcomeCalibrationRunner",
    "OutcomeCalibrationSet",
    "ReviewStatus",
    "ScenarioDefinition",
    "ScenarioLoadError",
    "SelectionMode",
    "SimilarityBand",
    "TaskCalibrationExample",
    "V7_BENCHMARK_ID",
    "V7_PATH",
    "load_gate_calibration",
    "load_outcome_calibration",
    "load_runtime_benchmark",
    "load_scenario",
    "load_scenarios",
    "load_maple_bench",
    "score_multiple_choice",
    "validate_maple_bench",
    "write_gate_calibration_report",
    "write_outcome_calibration_report",
]
