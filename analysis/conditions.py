"""Shared experiment/analysis CLI labels and stable saved-run identifiers."""

from collections.abc import Iterable, Sequence

CONDITION_LABELS = {
    "b0_unprotected": "No Protection",
    "b2_historical_ci": "Local-History CI",
    "b2_historical_ci_all_channels": "Online Atomic CI",
    "tgci_auto_region_gate": "TG-CI Auto-Region",
    "tgci_fixed_k4_gate": "TG-CI Full-Scope",
}


def condition_name(value: str) -> str:
    """Accept a public label or its canonical ID, but no other settings."""

    value = value.strip()
    for name, label in CONDITION_LABELS.items():
        if value in (name, label):
            return name
    raise ValueError(
        f"unknown condition {value!r}; choose from: "
        + ", ".join(CONDITION_LABELS.values())
    )


def select_conditions(
    available: Iterable[str], requested: Sequence[str] | None = None
) -> tuple[str, ...]:
    """Select only supported conditions, rejecting absent explicit requests."""

    available_names = set(available)
    selected = (
        available_names.intersection(CONDITION_LABELS)
        if requested is None
        else {condition_name(value) for value in requested}
    )
    if not selected or selected - available_names:
        raise ValueError(
            "unknown or empty condition selection: "
            f"{sorted(selected - available_names)}; available supported conditions: "
            + ", ".join(
                CONDITION_LABELS[name]
                for name in CONDITION_LABELS
                if name in available_names
            )
        )
    return tuple(name for name in CONDITION_LABELS if name in selected)
