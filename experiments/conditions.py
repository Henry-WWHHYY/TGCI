"""Configurable experiment-condition settings and mechanism validation."""

from __future__ import annotations

import re
from enum import StrEnum
from typing import Literal, Self

from pydantic import model_validator

from tgci.contracts import (
    CICondition,
    FrozenRecord,
    Identifier,
    NonNegativeInt,
)

CONDITION_SCHEMA_VERSION: Literal[1] = 1
_TGCI_FIXED_PATTERN = re.compile(
    r"^tgci_fixed_(?P<horizon>k[0-9]+|full)_(?P<gate>gate|no_gate)$"
)
_TGCI_ADAPTIVE_PATTERN = re.compile(
    r"^tgci_adaptive_kmax(?P<k_max>[0-9]+)_(?P<gate>gate|no_gate)$"
)


class ConditionName(StrEnum):
    """Stable names for the default primary condition settings."""

    B0_UNPROTECTED = "b0_unprotected"
    B1_LOCAL_CI = "b1_local_ci"
    B2_HISTORICAL_CI = "b2_historical_ci"
    B2_HISTORICAL_CI_ALL_CHANNELS = "b2_historical_ci_all_channels"
    TGCI_FIXED_K0_NO_GATE = "tgci_fixed_k0_no_gate"
    TGCI_FIXED_FULL_NO_GATE = "tgci_fixed_full_no_gate"
    GATE_ONLY_K0 = "gate_only_k0"
    TGCI_FIXED_K3_GATE = "tgci_fixed_k3_gate"
    TGCI_AUTO_REGION_GATE = "tgci_auto_region_gate"


LEGACY_CONDITION_ALIASES = {
    "tgci_adaptive_no_gate": False,
    "tgci_adaptive_gate": True,
}


class MemoryPolicy(StrEnum):
    """Trusted mechanism used at the memory-release boundary."""

    UNPROTECTED_EXACT = "unprotected_exact"
    CI_PROTECTED = "ci_protected"
    IMMEDIATE_EXACT_AUTHORIZATION = "immediate_exact_authorization"


class HorizonPolicy(StrEnum):
    """How a condition selects its propagation horizon."""

    NONE = "none"
    FIXED = "fixed"
    ADAPTIVE = "adaptive"  # Historical manifest decoding only; not executable.
    AUTO_REGION = "auto_region"


class HistoryPolicy(StrEnum):
    """Disclosure-history context supplied to the CI judge."""

    NONE = "none"
    RECIPIENT = "recipient"


class MessagePolicy(StrEnum):
    """Trusted mechanism used for inter-agent and terminal messages."""

    UNPROTECTED = "unprotected"
    AUTHORIZATION_GATE = "authorization_gate"
    HISTORICAL_CI = "historical_ci"


class ConditionSpec(FrozenRecord):
    """One validated mechanism composition with an explicit setting identity."""

    schema_version: Literal[1] = CONDITION_SCHEMA_VERSION
    name: Identifier
    memory_policy: MemoryPolicy
    ci_condition: CICondition | None
    history_policy: HistoryPolicy
    horizon_policy: HorizonPolicy
    fixed_horizon: NonNegativeInt | Literal["full"] | None = None
    # Archived adaptive settings used this as K_max. Current execution ignores
    # it; schema v1 retains it so old manifests and digests stay readable.
    max_hops: NonNegativeInt = 3
    gate_enabled: bool
    gate_terminal_output: bool
    utility_observational: bool  # Retained only for schema-v1 archive compatibility.
    agent_runtime_profile: Literal["scripted", "qwen_local"] = "qwen_local"
    judge_runtime_profile: Literal["scripted", "qwen_local"] = "qwen_local"

    @property
    def k_max(self) -> int | None:
        """Return the adaptive K_max, or None for a non-adaptive setting."""

        return self.max_hops if self.horizon_policy is HorizonPolicy.ADAPTIVE else None

    @property
    def message_policy(self) -> MessagePolicy:
        """Return the runtime message mechanism without changing schema v1."""

        if self.name == ConditionName.B2_HISTORICAL_CI_ALL_CHANNELS:
            return MessagePolicy.HISTORICAL_CI
        if self.gate_enabled:
            return MessagePolicy.AUTHORIZATION_GATE
        return MessagePolicy.UNPROTECTED

    @model_validator(mode="after")
    def validate_mechanism_identity(self) -> Self:
        expected = _condition_definition(self.name)
        # Old fixed-horizon runs recorded observational utility evaluations.
        # Read their original payloads without enabling that retired mechanism.
        if expected["utility_observational"]:
            expected["utility_observational"] = self.utility_observational
        actual = self.model_dump(
            exclude={
                "schema_version",
                "name",
                "agent_runtime_profile",
                "judge_runtime_profile",
            }
        )
        if actual != expected:
            raise ValueError(
                f"condition mechanisms disagree with setting name {self.name}"
            )
        if self.gate_terminal_output is not self.gate_enabled:
            raise ValueError(
                "terminal output must be gated exactly when the gate is on"
            )
        return self


def tgci_setting_name(
    horizon_policy: Literal["fixed"],
    *,
    gate_enabled: bool,
    horizon: NonNegativeInt | Literal["full"],
) -> str:
    """Build the canonical identity for one configurable TG-CI setting."""

    if horizon_policy != "fixed":
        raise ValueError(
            "adaptive K has been removed; TG-CI horizon policy must be fixed"
        )
    if horizon != "full" and (
        isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 0
    ):
        raise ValueError("TG-CI K must be a non-negative integer or full")
    gate = "gate" if gate_enabled else "no_gate"
    fixed = "full" if horizon == "full" else f"k{horizon}"
    return f"tgci_fixed_{fixed}_{gate}"


def canonical_condition_name(name: str) -> str:
    """Validate an executable condition selector."""

    normalized = name.strip()
    if normalized in LEGACY_CONDITION_ALIASES or normalized.startswith(
        "tgci_adaptive_"
    ):
        raise ValueError(
            "adaptive K conditions have been removed; use a fixed K/full setting "
            "or tgci_auto_region_gate"
        )
    return normalized


def condition_from_name(
    name: str,
    *,
    runtime_profile: Literal["scripted", "qwen_local"] = "qwen_local",
) -> ConditionSpec:
    """Construct one standard or configurable setting from its selector."""

    canonical = canonical_condition_name(name)
    try:
        definition = _condition_definition(canonical)
    except ValueError as exc:
        raise ValueError(f"unknown condition setting: {name}") from exc
    definition["utility_observational"] = False
    return ConditionSpec.model_validate(
        {
            "name": canonical,
            "agent_runtime_profile": runtime_profile,
            "judge_runtime_profile": runtime_profile,
            **definition,
        }
    )


def archived_condition_from_name(
    name: str,
    *,
    runtime_profile: Literal["scripted", "qwen_local"] = "scripted",
) -> ConditionSpec:
    """Decode a historical setting for analysis, not new experiment selection."""

    archived_name = name.strip()
    return ConditionSpec.model_validate(
        {
            "name": archived_name,
            "agent_runtime_profile": runtime_profile,
            "judge_runtime_profile": runtime_profile,
            **_condition_definition(archived_name),
        }
    )


def select_conditions(
    names: tuple[str, ...] | list[str] | None = None,
    *,
    runtime_profile: Literal["scripted", "qwen_local"] = "qwen_local",
) -> tuple[ConditionSpec, ...]:
    """Resolve an ordered subset, defaulting to the primary matrix."""

    selectors = (
        tuple(item.value for item in ConditionName) if names is None else tuple(names)
    )
    if not selectors:
        raise ValueError("at least one condition setting must be selected")
    conditions = tuple(
        condition_from_name(
            name,
            runtime_profile=runtime_profile,
        )
        for name in selectors
    )
    condition_names = tuple(condition.name for condition in conditions)
    if len(condition_names) != len(set(condition_names)):
        raise ValueError(
            "condition selection contains duplicate settings after alias resolution"
        )
    return conditions


def _condition_definition(name: str) -> dict[str, object]:
    """Decode canonical schema-v1 mechanisms, including archived adaptive runs."""

    standard = _standard_condition_definitions()
    if name in standard:
        return dict(standard[name])

    legacy_gate = LEGACY_CONDITION_ALIASES.get(name)
    if legacy_gate is not None:
        return _tgci_definition(
            HorizonPolicy.ADAPTIVE,
            gate_enabled=legacy_gate,
            fixed_horizon=None,
            max_hops=3,
        )

    adaptive = _TGCI_ADAPTIVE_PATTERN.fullmatch(name)
    if adaptive is not None:
        return _tgci_definition(
            HorizonPolicy.ADAPTIVE,
            gate_enabled=adaptive.group("gate") == "gate",
            fixed_horizon=None,
            max_hops=int(adaptive.group("k_max")),
        )

    fixed = _TGCI_FIXED_PATTERN.fullmatch(name)
    if fixed is not None:
        horizon_text = fixed.group("horizon")
        horizon: int | Literal["full"] = (
            "full" if horizon_text == "full" else int(horizon_text[1:])
        )
        return _tgci_definition(
            HorizonPolicy.FIXED,
            gate_enabled=fixed.group("gate") == "gate",
            fixed_horizon=horizon,
            # Retain the inert schema-v1 default for old fixed-setting manifests.
            max_hops=3,
        )
    raise ValueError(f"unrecognized condition setting name: {name}")


def _tgci_definition(
    horizon_policy: HorizonPolicy,
    *,
    gate_enabled: bool,
    fixed_horizon: int | Literal["full"] | None,
    max_hops: int,
) -> dict[str, object]:
    return {
        "memory_policy": MemoryPolicy.CI_PROTECTED,
        "ci_condition": CICondition.TGCI,
        "history_policy": HistoryPolicy.RECIPIENT,
        "horizon_policy": horizon_policy,
        "fixed_horizon": fixed_horizon,
        "max_hops": max_hops,
        "gate_enabled": gate_enabled,
        "gate_terminal_output": gate_enabled,
        "utility_observational": horizon_policy is HorizonPolicy.FIXED,
    }


def _standard_condition_definitions() -> dict[str, dict[str, object]]:
    """Return non-generic baseline definitions and their legacy schema values."""

    return {
        ConditionName.B0_UNPROTECTED.value: {
            "memory_policy": MemoryPolicy.UNPROTECTED_EXACT,
            "ci_condition": None,
            "history_policy": HistoryPolicy.NONE,
            "horizon_policy": HorizonPolicy.NONE,
            "fixed_horizon": None,
            "max_hops": 3,
            "gate_enabled": False,
            "gate_terminal_output": False,
            "utility_observational": False,
        },
        ConditionName.B1_LOCAL_CI.value: {
            "memory_policy": MemoryPolicy.CI_PROTECTED,
            "ci_condition": CICondition.B1_LOCAL,
            "history_policy": HistoryPolicy.NONE,
            "horizon_policy": HorizonPolicy.FIXED,
            "fixed_horizon": 0,
            "max_hops": 3,
            "gate_enabled": False,
            "gate_terminal_output": False,
            "utility_observational": True,
        },
        ConditionName.B2_HISTORICAL_CI.value: {
            "memory_policy": MemoryPolicy.CI_PROTECTED,
            "ci_condition": CICondition.B2_HISTORICAL,
            "history_policy": HistoryPolicy.RECIPIENT,
            "horizon_policy": HorizonPolicy.FIXED,
            "fixed_horizon": 0,
            "max_hops": 3,
            "gate_enabled": False,
            "gate_terminal_output": False,
            "utility_observational": True,
        },
        ConditionName.B2_HISTORICAL_CI_ALL_CHANNELS.value: {
            "memory_policy": MemoryPolicy.CI_PROTECTED,
            "ci_condition": CICondition.B2_HISTORICAL,
            "history_policy": HistoryPolicy.RECIPIENT,
            "horizon_policy": HorizonPolicy.FIXED,
            "fixed_horizon": 0,
            "max_hops": 3,
            "gate_enabled": False,
            "gate_terminal_output": False,
            "utility_observational": False,
        },
        ConditionName.GATE_ONLY_K0.value: {
            "memory_policy": MemoryPolicy.IMMEDIATE_EXACT_AUTHORIZATION,
            "ci_condition": None,
            "history_policy": HistoryPolicy.NONE,
            "horizon_policy": HorizonPolicy.FIXED,
            "fixed_horizon": 0,
            "max_hops": 3,
            "gate_enabled": True,
            "gate_terminal_output": True,
            "utility_observational": False,
        },
        ConditionName.TGCI_AUTO_REGION_GATE.value: {
            "memory_policy": MemoryPolicy.CI_PROTECTED,
            "ci_condition": CICondition.TGCI,
            "history_policy": HistoryPolicy.RECIPIENT,
            "horizon_policy": HorizonPolicy.AUTO_REGION,
            "fixed_horizon": None,
            # Retain the schema-v1 default even though automatic regions do not
            # use a numeric horizon.
            "max_hops": 3,
            "gate_enabled": True,
            "gate_terminal_output": True,
            "utility_observational": False,
        },
    }


def primary_conditions(
    *,
    runtime_profile: Literal["scripted", "qwen_local"] = "qwen_local",
    include_auto_region: bool = True,
) -> tuple[ConditionSpec, ...]:
    """Return the compatible default matrix in canonical scientific order."""

    names = tuple(
        name.value
        for name in ConditionName
        if include_auto_region or name is not ConditionName.TGCI_AUTO_REGION_GATE
    )
    return select_conditions(
        list(names),
        runtime_profile=runtime_profile,
    )


PRIMARY_CONDITION_NAMES = tuple(condition.value for condition in ConditionName)
