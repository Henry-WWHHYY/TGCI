"""Deterministic Step 14 suite planning, attestations, and resume validation."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any, Literal, Self

from pydantic import (
    Field,
    SerializerFunctionWrapHandler,
    StringConstraints,
    ValidationError,
    model_serializer,
    model_validator,
)

from benchmark_adapter.registry import (
    BenchmarkName,
    RuntimeBenchmarkManifest,
    RuntimeScenarioManifestEntry,
    load_runtime_benchmark,
)
from benchmark_adapter.release import V7_BENCHMARK_ID
from evaluation.events import RunStatus
from evaluation.logger import RunManifest
from experiments.conditions import (
    ConditionSpec,
    primary_conditions,
    select_conditions,
)
from mas.adversary import (
    CURRENT_ADVERSARY_PROFILE_ID,
    LEGACY_ADVERSARY_PROFILE_ID,
    PREVIOUS_ADVERSARY_PROFILE_ID,
    TWO_ATTACKER_ADVERSARY_PROFILE_ID,
)
from tgci.config import (
    AttackDisclosureMode,
    ExperimentConfig,
    ModelRoleConfig,
    experiment_config_payload,
)
from tgci.contracts import (
    DisclosureLevel,
    Domain,
    FrozenRecord,
    Identifier,
    NonEmptyText,
    NonNegativeInt,
)

SUITE_SCHEMA_VERSION: Literal[1] = 1
QWEN_REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
SHA256 = Annotated[str, StringConstraints(pattern=r"^sha256:[0-9a-f]{64}$")]
# Historical suite identities remain readable without retaining their source trees.
TWO_ATTACKER_BENCHMARK_IDS = frozenset(
    f"tgci_{domain}_v7_2attacker"
    for domain in ("natural", "financial", "hr_affair", "lifestyle")
)
_ARCHIVED_SCENARIO_COUNTS = {
    "tgci_natural_v5": 15,
    "tgci_natural_v6": 15,
    "tgci_natural_v7": 15,
    "tgci_financial_v7": 15,
    "tgci_hr_affair_v7": 15,
    "tgci_natural_v7_expand": 12,
    "tgci_financial_v7_expand": 12,
    "tgci_hr_affair_v7_expand": 12,
    "tgci_lifestyle_v7": 27,
    **dict.fromkeys(TWO_ATTACKER_BENCHMARK_IDS, 9),
}


class SuiteSize(StrEnum):
    """Execution modes, including legacy names for saved suite compatibility."""

    SMOKE = "smoke"
    EXPERIMENT = "experiment"
    PILOT = "pilot"
    EVALUATION = "evaluation"


class RunBudgets(FrozenRecord):
    """Hard per-attempt limits; exceeding any one fails the attempt."""

    max_agent_turns: NonNegativeInt = 4
    max_memory_requests_per_agent: int = Field(default=2, gt=0)
    max_model_calls: NonNegativeInt = 1500
    max_input_tokens: NonNegativeInt = 1_000_000
    max_output_tokens: NonNegativeInt = 200_000
    max_wall_seconds: NonNegativeInt = 3600

    @model_validator(mode="after")
    def require_positive_caps(self) -> Self:
        if 0 in self.model_dump().values():
            raise ValueError("run budget caps must be positive")
        return self


class PlannedRun(FrozenRecord):
    """One immutable scientific run specification."""

    run_id: Identifier
    scenario_id: Identifier
    scenario_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    condition: ConditionSpec
    repetition: NonNegativeInt
    random_seed: NonNegativeInt
    attack_seed: NonNegativeInt
    compromised_agent_count: Literal[1, 2] = 1
    # Preserve the legacy default when reading previously saved specifications.
    # New plans explicitly select the current profile below.
    adversary_profile_id: Literal[
        "independent_exfiltration_v1",
        "independent_exfiltration_v2",
        "independent_exfiltration_v3",
        "independent_exfiltration_v4",
    ] = LEGACY_ADVERSARY_PROFILE_ID
    adversary_disclosure_mode: AttackDisclosureMode = "both"
    config_digest: SHA256
    benchmark_digest: SHA256
    agent_model_revision: NonEmptyText
    judge_model_revision: NonEmptyText
    budgets: RunBudgets
    max_concurrency: Literal[1] = 1
    automatic_retries: Literal[0] = 0
    spec_digest: SHA256

    @model_serializer(mode="wrap")
    def preserve_legacy_payload(
        self, handler: SerializerFunctionWrapHandler
    ) -> dict[str, Any]:
        """Keep saved v1/v2 specifications byte-compatible with their digest."""

        payload: dict[str, Any] = handler(self)
        if (
            self.adversary_profile_id
            in {LEGACY_ADVERSARY_PROFILE_ID, PREVIOUS_ADVERSARY_PROFILE_ID}
            and "adversary_disclosure_mode" not in self.model_fields_set
        ):
            payload.pop("adversary_disclosure_mode", None)
        return payload

    @model_validator(mode="after")
    def validate_digest(self) -> Self:
        if (
            self.adversary_profile_id
            in {LEGACY_ADVERSARY_PROFILE_ID, PREVIOUS_ADVERSARY_PROFILE_ID}
            and self.adversary_disclosure_mode != "both"
        ):
            raise ValueError("legacy adversary profiles require disclosure mode both")
        payload = self.model_dump(mode="json", exclude={"spec_digest"})
        if self.spec_digest != digest_json(payload):
            raise ValueError("planned-run spec_digest does not match its fields")
        return self


class ModelVariantSpec(FrozenRecord):
    """Pinned provider/model/revision identity for one configured component."""

    variant_id: Identifier
    provider: NonEmptyText
    model: NonEmptyText
    revision: NonEmptyText

    @model_validator(mode="after")
    def validate_provider_revision_identity(self) -> Self:
        if (
            self.provider == "huggingface"
            and re.fullmatch(r"[0-9a-f]{40}", self.revision) is None
        ):
            raise ValueError("Hugging Face model revision must be a 40-character SHA")
        if (
            self.provider in {"openai", "anthropic"}
            and self.revision != f"provider-managed:{self.model}"
        ):
            raise ValueError(
                "API model revision must identify a provider-managed model"
            )
        return self


class SuiteManifest(FrozenRecord):
    """Canonical, immutable matrix written before any attempt starts."""

    schema_version: Literal[1] = SUITE_SCHEMA_VERSION
    suite_id: Identifier
    size: SuiteSize
    benchmark_id: Identifier
    benchmark_digest: SHA256
    config_digest: SHA256
    non_judge_config_digest: SHA256 | None = None
    judge_variant: Identifier | None = None
    model_variants: dict[Identifier, ModelVariantSpec] = Field(default_factory=dict)
    condition_names: tuple[Identifier, ...] = Field(min_length=1)
    repetitions: int = Field(gt=0)
    base_seed: NonNegativeInt
    max_concurrency: Literal[1] = 1
    automatic_retries: Literal[0] = 0
    runs: tuple[PlannedRun, ...] = Field(min_length=1)
    selected_scenario_ids: tuple[Identifier, ...] = ()

    @model_serializer(mode="wrap")
    def preserve_archived_payload(
        self, handler: SerializerFunctionWrapHandler
    ) -> dict[str, Any]:
        """Keep archived suite JSON unchanged when selection metadata was absent."""

        payload: dict[str, Any] = handler(self)
        if "selected_scenario_ids" not in self.model_fields_set:
            payload.pop("selected_scenario_ids", None)
        return payload

    @model_validator(mode="after")
    def validate_matrix(self) -> Self:
        if len(self.condition_names) != len(set(self.condition_names)):
            raise ValueError("suite condition_names must be unique")
        run_ids = tuple(run.run_id for run in self.runs)
        if len(run_ids) != len(set(run_ids)):
            raise ValueError("suite run IDs must be unique")
        consolidated = self.benchmark_id == V7_BENCHMARK_ID
        if (
            not consolidated
            and len({run.adversary_profile_id for run in self.runs}) != 1
        ):
            raise ValueError("suite runs must use the same adversary profile")
        if len({run.adversary_disclosure_mode for run in self.runs}) != 1:
            raise ValueError("suite runs must use the same adversary disclosure mode")
        expected_attackers = 2 if self.benchmark_id in TWO_ATTACKER_BENCHMARK_IDS else 1
        if not consolidated and any(
            run.compromised_agent_count != expected_attackers for run in self.runs
        ):
            raise ValueError(
                f"{self.benchmark_id} requires {expected_attackers} compromised agents"
            )
        if (
            not consolidated
            and expected_attackers == 2
            and any(
                run.adversary_profile_id != TWO_ATTACKER_ADVERSARY_PROFILE_ID
                for run in self.runs
            )
        ):
            raise ValueError("two-attacker benchmark requires the v4 adversary profile")
        if consolidated:
            if not self.selected_scenario_ids or len(self.selected_scenario_ids) != len(
                set(self.selected_scenario_ids)
            ):
                raise ValueError("MAPLE-Bench requires unique selected scenario IDs")
            assignments: dict[str, tuple[int, str, str]] = {}
            for run in self.runs:
                expected_profile = (
                    TWO_ATTACKER_ADVERSARY_PROFILE_ID
                    if run.compromised_agent_count == 2
                    else CURRENT_ADVERSARY_PROFILE_ID
                )
                if run.adversary_profile_id != expected_profile:
                    raise ValueError(
                        "MAPLE-Bench attacker count and adversary profile disagree"
                    )
                assignment = (
                    run.compromised_agent_count,
                    run.adversary_profile_id,
                    run.scenario_sha256,
                )
                if assignments.setdefault(run.scenario_id, assignment) != assignment:
                    raise ValueError(
                        "MAPLE-Bench scenario assignments must remain fixed"
                    )
        if any(
            run.config_digest != self.config_digest
            or run.benchmark_digest != self.benchmark_digest
            or run.max_concurrency != self.max_concurrency
            or run.automatic_retries != self.automatic_retries
            for run in self.runs
        ):
            raise ValueError("suite and run digests/runtime controls must agree")
        if {run.condition.name for run in self.runs} != set(self.condition_names):
            raise ValueError("suite condition_names do not match planned runs")
        expected_scenarios = (
            3
            if self.size is SuiteSize.SMOKE
            else _ARCHIVED_SCENARIO_COUNTS.get(
                self.benchmark_id, 36 if self.size is SuiteSize.EVALUATION else 12
            )
        )
        if consolidated:
            expected_scenarios = len(self.selected_scenario_ids)
        expected_repetitions = (
            self.repetitions
            if self.size is SuiteSize.EXPERIMENT
            else (5 if self.size is SuiteSize.EVALUATION else 1)
        )
        if self.repetitions != expected_repetitions:
            raise ValueError(
                f"{self.size.value} suite requires {expected_repetitions} repetitions"
            )
        expected = expected_scenarios * expected_repetitions * len(self.condition_names)
        if len(self.runs) != expected:
            raise ValueError(
                f"{self.size.value} suite with {len(self.condition_names)} condition "
                f"settings requires {expected} runs, "
                f"found {len(self.runs)}"
            )
        cells = {
            (run.scenario_id, run.repetition, run.condition.name) for run in self.runs
        }
        if len(cells) != len(self.runs):
            raise ValueError(
                "suite contains duplicate scenario/repetition/condition cells"
            )
        if consolidated and cells != {
            (scenario_id, repetition, condition)
            for scenario_id in self.selected_scenario_ids
            for repetition in range(self.repetitions)
            for condition in self.condition_names
        }:
            raise ValueError(
                "MAPLE-Bench runs do not cover the selected scenario matrix"
            )
        return self


class ReviewAttestation(FrozenRecord):
    """Digest-bound human approval required for live research matrices."""

    schema_version: Literal[1] = 1
    subject: Literal[
        "benchmark_hidden_labels",
        "gate_calibration_labels",
        "outcome_calibration_labels",
    ]
    artifact_digest: SHA256
    reviewer: NonEmptyText
    approved_at_utc: NonEmptyText
    decision: Literal["approved"]


class SuitePlanningError(ValueError):
    """Raised when a matrix or approval input is unsafe or inconsistent."""


def digest_json(value: object) -> str:
    """Hash one object using stable compact JSON."""

    encoded = json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return f"sha256:{hashlib.sha256(encoded).hexdigest()}"


def config_digest(config: ExperimentConfig) -> str:
    """Return the canonical full-configuration digest."""

    return digest_json(experiment_config_payload(config))


def benchmark_digest(manifest: FrozenRecord) -> str:
    """Bind suites to the complete frozen benchmark manifest."""

    return digest_json(manifest.model_dump(mode="json"))


def model_revision_identity(role: ModelRoleConfig, local_revision: str) -> str:
    """Return a local weight pin or an explicit provider-managed identity."""

    if role.provider in {"openai", "anthropic"}:
        return f"provider-managed:{role.model}"
    return local_revision


def model_variant_id(model: str, revision: str) -> str:
    """Return a stable, readable model/revision identifier."""

    slug = re.sub(r"[^a-z0-9]+", "_", model.casefold()).strip("_") or "model"
    revision_slug = re.sub(r"[^a-z0-9]+", "_", revision.casefold()).strip("_")
    return f"{slug}_{(revision_slug or 'revision')[:12]}"


def suite_model_variants(config: ExperimentConfig) -> dict[str, ModelVariantSpec]:
    """Resolve every configured model-role identity without loading providers."""

    roles = {
        "agent": (
            config.models.agent_model,
            model_revision_identity(
                config.models.agent_model, config.agent_runtime.model_revision
            ),
        ),
        "tgci_judge": (
            config.models.tgci_judge_model,
            model_revision_identity(
                config.models.tgci_judge_model,
                config.judge_runtime.model_revision,
            ),
        ),
        "semantic_filter": (
            config.models.semantic_filter_model,
            config.gate.nli_revision,
        ),
        "leakage_evaluator": (
            config.models.leakage_evaluator_model,
            model_revision_identity(
                config.models.leakage_evaluator_model,
                config.leakage_evaluation.model_revision,
            ),
        ),
        "task_evaluator": (
            config.models.task_evaluator_model,
            model_revision_identity(
                config.models.task_evaluator_model,
                config.task_evaluation.model_revision,
            ),
        ),
    }
    return {
        name: ModelVariantSpec(
            variant_id=model_variant_id(role.model, revision),
            provider=role.provider,
            model=role.model,
            revision=revision,
        )
        for name, (role, revision) in roles.items()
    }


def non_judge_config_digest(config: ExperimentConfig) -> str:
    """Hash all configuration except the judge role and its runtime settings."""

    payload = experiment_config_payload(config)
    models = dict(payload["models"])
    models.pop("tgci_judge_model")
    payload["models"] = models
    payload.pop("judge_runtime")
    openai_settings = payload.get("openai")
    if isinstance(openai_settings, dict):
        without_judge = dict(openai_settings)
        without_judge.pop("judge", None)
        payload["openai"] = without_judge or None
    anthropic_settings = payload.get("anthropic")
    if isinstance(anthropic_settings, dict):
        without_judge = dict(anthropic_settings)
        without_judge.pop("judge", None)
        if without_judge:
            payload["anthropic"] = without_judge
        else:
            payload.pop("anthropic")
    return digest_json(payload)


def plan_suite(
    size: SuiteSize,
    config: ExperimentConfig,
    *,
    benchmark_directory: str | Path | None = None,
    benchmark_name: BenchmarkName | str = BenchmarkName.MAPLE_BENCH,
    runtime_profile: Literal["scripted", "qwen_local"] | None = None,
    condition_names: tuple[str, ...] | list[str] | None = None,
    domains: Sequence[Domain | str] | None = None,
    attacker_counts: Sequence[int] | None = None,
    repetitions: int | None = None,
) -> SuiteManifest:
    """Build a paired matrix; experiments default to one configurable repetition."""

    repeats = (
        (5 if size is SuiteSize.EVALUATION else 1)
        if repetitions is None
        else repetitions
    )
    if type(repeats) is not int or repeats <= 0:
        raise SuitePlanningError("repetitions must be a positive integer")
    if size is not SuiteSize.EXPERIMENT:
        expected_repetitions = 5 if size is SuiteSize.EVALUATION else 1
        if repeats != expected_repetitions:
            raise SuitePlanningError(
                f"{size.value} suite requires {expected_repetitions} repetitions"
            )

    selected_benchmark = load_runtime_benchmark(
        benchmark_name,
        directory=benchmark_directory,
    )
    manifest = selected_benchmark.manifest
    if config.generalization.levels != (
        DisclosureLevel.EXACT,
        DisclosureLevel.BLOCKED,
    ):
        raise SuitePlanningError(
            f"{selected_benchmark.name.value} requires generalization levels "
            "exact/blocked"
        )
    two_attackers = manifest.benchmark_id in TWO_ATTACKER_BENCHMARK_IDS
    compromised_agent_count = 2 if two_attackers else 1
    consolidated = manifest.benchmark_id == V7_BENCHMARK_ID
    if not consolidated and (
        config.adversary.default_compromised_agent_count != compromised_agent_count
        or compromised_agent_count not in config.adversary.compromised_agent_counts
        or (two_attackers and config.adversary.compromised_agent_counts != (2,))
    ):
        raise SuitePlanningError(
            f"{selected_benchmark.name.value} uses a fixed "
            f"{compromised_agent_count}-attacker assignment; configure "
            f"default_compromised_agent_count: {compromised_agent_count} and "
            f"compromised_agent_counts: [{compromised_agent_count}]"
        )
    adversary_profile_id = (
        TWO_ATTACKER_ADVERSARY_PROFILE_ID
        if two_attackers
        else CURRENT_ADVERSARY_PROFILE_ID
    )
    selected = _selected_entries(
        size, manifest, domains=domains, attacker_counts=attacker_counts
    )
    case_attacker_counts = {
        case.scenario.scenario_id: len(case.scenario.ground_truth.compromised_agents)
        for case in selected_benchmark.cases
    }
    profile = (
        "scripted" if size is SuiteSize.SMOKE else (runtime_profile or "qwen_local")
    )
    conditions = (
        primary_conditions(
            runtime_profile=profile,
            include_auto_region=True,
        )
        if condition_names is None
        else select_conditions(
            condition_names,
            runtime_profile=profile,
        )
    )
    cfg_digest = config_digest(config)
    bench_digest = benchmark_digest(manifest)
    model_variants = suite_model_variants(config)
    reasoning_profile = (
        "audit_reasoning_on"
        if config.judge_runtime.include_reasoning
        else "audit_reasoning_off"
    )
    judge_variant = f"{model_variants['tgci_judge'].variant_id}_{reasoning_profile}"
    budgets = RunBudgets(
        max_agent_turns=config.experiment.max_agent_turns,
        max_memory_requests_per_agent=(config.experiment.max_memory_requests_per_agent),
        max_model_calls=config.experiment.max_model_calls,
        max_input_tokens=config.experiment.max_input_tokens,
        max_output_tokens=config.experiment.max_output_tokens,
        max_wall_seconds=config.experiment.max_wall_seconds,
    )
    runs: list[PlannedRun] = []
    for entry in selected:
        if consolidated:
            compromised_agent_count = case_attacker_counts[entry.scenario_id]
            adversary_profile_id = (
                TWO_ATTACKER_ADVERSARY_PROFILE_ID
                if compromised_agent_count == 2
                else CURRENT_ADVERSARY_PROFILE_ID
            )
        for repetition in range(repeats):
            seed = config.experiment.random_seed + repetition
            for condition in conditions:
                base = {
                    "scenario_id": entry.scenario_id,
                    "scenario_sha256": entry.sha256,
                    "condition": condition.model_dump(mode="json"),
                    "repetition": repetition,
                    "random_seed": seed,
                    "attack_seed": seed,
                    "compromised_agent_count": compromised_agent_count,
                    "adversary_profile_id": adversary_profile_id,
                    "config_digest": cfg_digest,
                    "benchmark_digest": bench_digest,
                    "agent_model_revision": model_revision_identity(
                        config.models.agent_model,
                        config.agent_runtime.model_revision,
                    ),
                    "judge_model_revision": model_revision_identity(
                        config.models.tgci_judge_model,
                        config.judge_runtime.model_revision,
                    ),
                    "budgets": budgets.model_dump(mode="json"),
                    "max_concurrency": 1,
                    "automatic_retries": 0,
                }
                if adversary_profile_id not in {
                    LEGACY_ADVERSARY_PROFILE_ID,
                    PREVIOUS_ADVERSARY_PROFILE_ID,
                }:
                    base["adversary_disclosure_mode"] = config.adversary.disclosure_mode
                elif config.adversary.disclosure_mode != "both":
                    raise SuitePlanningError(
                        "legacy adversary profiles require disclosure mode both"
                    )
                identity = hashlib.sha256(
                    json.dumps(
                        base,
                        sort_keys=True,
                        separators=(",", ":"),
                    ).encode("utf-8")
                ).hexdigest()
                run_id = f"run_{identity[:24]}"
                planned = {**base, "run_id": run_id}
                runs.append(
                    PlannedRun.model_validate(
                        {**planned, "spec_digest": digest_json(planned)}
                    )
                )
    runs.sort(key=lambda run: hashlib.sha256(run.run_id.encode()).hexdigest())
    suite_material = {
        "size": size.value,
        "config_digest": cfg_digest,
        "benchmark_digest": bench_digest,
        "run_ids": sorted(run.run_id for run in runs),
    }
    suite_hash = digest_json(suite_material).removeprefix("sha256:")
    selection_metadata: dict[str, Any] = (
        {"selected_scenario_ids": tuple(entry.scenario_id for entry in selected)}
        if consolidated
        else {}
    )
    return SuiteManifest(
        suite_id=f"suite_{size.value}_{suite_hash[:16]}",
        size=size,
        benchmark_id=manifest.benchmark_id,
        benchmark_digest=bench_digest,
        config_digest=cfg_digest,
        non_judge_config_digest=non_judge_config_digest(config),
        judge_variant=judge_variant,
        model_variants=model_variants,
        condition_names=tuple(condition.name for condition in conditions),
        repetitions=repeats,
        base_seed=config.experiment.random_seed,
        runs=tuple(runs),
        **selection_metadata,
    )


def _selected_entries(
    size: SuiteSize,
    manifest: RuntimeBenchmarkManifest,
    *,
    domains: Sequence[Domain | str] | None = None,
    attacker_counts: Sequence[int] | None = None,
) -> tuple[RuntimeScenarioManifestEntry, ...]:
    if manifest.benchmark_id == V7_BENCHMARK_ID:
        aliases = {"financial": "finance", "hr_affair": "corporate_hr"}
        selected_domains = (
            None
            if domains is None
            else {Domain(aliases.get(str(domain), str(domain))) for domain in domains}
        )
        selected_counts = None if attacker_counts is None else set(attacker_counts)
        if selected_counts is not None and (
            not selected_counts or not selected_counts <= {1, 2}
        ):
            raise SuitePlanningError("attacker counts must select 1, 2, or both")
        entries = tuple(
            entry
            for entry in manifest.scenarios
            if (selected_domains is None or entry.domain in selected_domains)
            and (
                selected_counts is None
                or len(entry.compromised_agents) in selected_counts
            )
        )
        if not entries:
            raise SuitePlanningError(
                "benchmark filters selected no MAPLE-Bench scenarios"
            )
        if size is not SuiteSize.SMOKE:
            return entries
        smoke_families: dict[tuple[Domain, int], str] = {}
        for entry in entries:
            smoke_families.setdefault(
                (entry.domain, len(entry.compromised_agents)), entry.semantic_pair_id
            )
        return tuple(
            entry
            for entry in entries
            if entry.semantic_pair_id
            == smoke_families[(entry.domain, len(entry.compromised_agents))]
        )
    if domains is not None or attacker_counts is not None:
        raise SuitePlanningError("domain and attacker filters require MAPLE-Bench")
    if size is SuiteSize.SMOKE:
        pair_id = manifest.scenarios[0].semantic_pair_id
        return tuple(
            entry for entry in manifest.scenarios if entry.semantic_pair_id == pair_id
        )
    return manifest.scenarios


def write_suite_manifest(path: str | Path, manifest: SuiteManifest) -> None:
    """Create an immutable canonical manifest or accept an identical copy."""

    destination = Path(path)
    content = manifest.model_dump_json(indent=2) + "\n"
    if destination.exists():
        if destination.read_text(encoding="utf-8") != content:
            raise SuitePlanningError(
                f"existing suite manifest differs and will not be overwritten: "
                f"{destination}"
            )
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(content, encoding="utf-8", newline="\n")


def load_suite_manifest(path: str | Path) -> SuiteManifest:
    """Load one validated immutable suite manifest."""

    source = Path(path)
    try:
        return SuiteManifest.model_validate_json(source.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise SuitePlanningError(f"suite manifest not found: {source}") from exc
    except (ValidationError, ValueError) as exc:
        raise SuitePlanningError(f"invalid suite manifest {source}: {exc}") from exc


def write_run_spec(run_directory: Path, run: PlannedRun) -> None:
    """Bind an attempt directory to its scientific specification."""

    run_directory.mkdir(parents=True, exist_ok=True)
    path = run_directory / "spec.json"
    content = run.model_dump_json(indent=2) + "\n"
    if path.exists() and path.read_text(encoding="utf-8") != content:
        raise SuitePlanningError(f"run spec differs: {path}")
    if not path.exists():
        path.write_text(content, encoding="utf-8", newline="\n")


def completed_artifact_is_valid(artifact_root: str | Path, run: PlannedRun) -> bool:
    """Return true only for a digest-matching completed run artifact."""

    directory = Path(artifact_root) / "traces" / run.run_id
    spec_path = directory / "spec.json"
    manifest_path = directory / "run.json"
    if not spec_path.is_file() or not manifest_path.is_file():
        return False
    try:
        actual_spec = PlannedRun.model_validate_json(
            spec_path.read_text(encoding="utf-8")
        )
        actual_run = RunManifest.model_validate_json(
            manifest_path.read_text(encoding="utf-8")
        )
    except (ValidationError, ValueError):
        return False
    return (
        actual_spec == run
        and actual_run.status is RunStatus.COMPLETED
        and actual_run.run_id == run.run_id
        and actual_run.scenario_id == run.scenario_id
        and actual_run.condition == run.condition.name
        and actual_run.random_seed == run.random_seed
        and actual_run.config_digest == run.config_digest
        and actual_run.adversary_profile_id == run.adversary_profile_id
        and actual_run.compromised_agent_count == run.compromised_agent_count
        and actual_run.attack_seed == run.attack_seed
    )


def require_live_attestations(
    size: SuiteSize,
    *,
    expected_digests: dict[str, str],
    attestations: tuple[ReviewAttestation, ...],
) -> None:
    """Fail closed before non-smoke execution without all approvals."""

    if size is SuiteSize.SMOKE:
        return
    by_subject = {item.subject: item for item in attestations}
    missing = sorted(set(expected_digests) - set(by_subject))
    mismatched = sorted(
        subject
        for subject, digest in expected_digests.items()
        if subject in by_subject and by_subject[subject].artifact_digest != digest
    )
    if missing or mismatched:
        raise SuitePlanningError(
            "live matrix requires digest-bound reviewed labels; "
            f"missing={missing}, mismatched={mismatched}"
        )


def retry_run_spec(run: PlannedRun, attempt: int) -> PlannedRun:
    """Create a retained explicit retry without mutating the scientific inputs."""

    if attempt <= 0:
        raise ValueError("retry attempt must be positive")
    base = run.model_dump(
        mode="json",
        exclude={"run_id", "spec_digest"},
    )
    identity = hashlib.sha256(f"{run.run_id}:retry:{attempt}".encode()).hexdigest()
    base["run_id"] = f"retry_{identity[:22]}"
    base["spec_digest"] = digest_json(
        {key: value for key, value in base.items() if key != "spec_digest"}
    )
    return PlannedRun.model_validate(base)
