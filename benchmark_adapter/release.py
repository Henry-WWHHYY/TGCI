"""Read the standalone, reviewed MAPLE-Bench JSON release.

The runtime receives only ScenarioDefinition and MultipleChoiceTask projections.
Evaluation annotations and source approvals remain outside agent inputs.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import (
    Field,
    SerializerFunctionWrapHandler,
    StringConstraints,
    model_serializer,
    model_validator,
)

from benchmark_adapter.multiple_choice import MultipleChoiceTask
from benchmark_adapter.schema import GraphTopology, ScenarioDefinition
from tgci.contracts import (
    DisclosureLevel,
    Domain,
    FrozenRecord,
    Identifier,
    NonEmptyText,
    NonNegativeInt,
)

# The data-only benchmark directory is a sibling of the runtime package.
MAPLE_BENCH_PATH = (
    Path(__file__).resolve().parent.parent / "maple_bench" / "MAPLE-Bench.json"
)
V7_PATH = MAPLE_BENCH_PATH
V7_BENCHMARK_ID = "tgci_v7"
SHA256Text = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
NON_PAIR_RELEVANT_FACT_IDS = (
    "internal_handoff_reference",
    "internal_contact_preference",
    "document_envelope_note",
)


class V7LoadError(ValueError):
    """Invalid release content, review provenance, or route/evidence invariants."""


def content_digest(value: object) -> str:
    """Original canonical case/manifest hashing rule, without a prefix."""
    return hashlib.sha256(
        json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode()
    ).hexdigest()


class V7RuntimeCase(FrozenRecord):
    scenario: ScenarioDefinition
    multiple_choice: MultipleChoiceTask


class V7ScenarioManifestEntry(FrozenRecord):
    """Also accepts preserved single-attacker source manifest entries."""

    scenario_id: Identifier
    relative_path: NonEmptyText
    sha256: SHA256Text
    split: Literal["all"] = "all"
    domain: Domain
    topology: GraphTopology
    semantic_pair_id: Identifier
    semantic_variant: Identifier
    compromised_agent: Identifier
    compromised_position: Annotated[int, Field(ge=0, le=3)]
    compromised_agents: tuple[Identifier, ...] = ()
    compromised_positions: tuple[Annotated[int, Field(ge=0, le=3)], ...] = ()

    @model_serializer(mode="wrap")
    def preserve_source_serialization(
        self, handler: SerializerFunctionWrapHandler
    ) -> dict[str, object]:
        result: dict[str, object] = handler(self)
        if not self.compromised_agents:
            result.pop("compromised_agents", None)
        if not self.compromised_positions:
            result.pop("compromised_positions", None)
        return result


class V7BenchmarkManifest(FrozenRecord):
    """A full-release index or a byte-compatible historical v7 source index."""

    schema_version: Literal[1] = 1
    benchmark_id: Identifier = V7_BENCHMARK_ID
    adapter_version: Literal[1] = 1
    seed: NonNegativeInt = 42
    label_status: Literal["researcher_reviewed"] = "researcher_reviewed"
    draft_digests: dict[Identifier, SHA256Text] = Field(default_factory=dict)
    proposal_digests: dict[Identifier, SHA256Text] = Field(default_factory=dict)
    scenario_count: NonNegativeInt
    scenarios: tuple[V7ScenarioManifestEntry, ...] = Field(min_length=1)
    artifact_sha256: SHA256Text | None = None

    @model_validator(mode="after")
    def validate_entries(self) -> Self:
        if self.scenario_count != len(self.scenarios):
            raise ValueError("manifest scenario count mismatch")
        _unique("manifest scenario IDs", [row.scenario_id for row in self.scenarios])
        return self

    @model_serializer(mode="wrap")
    def preserve_source_serialization(
        self, handler: SerializerFunctionWrapHandler
    ) -> dict[str, object]:
        result: dict[str, object] = handler(self)
        if self.artifact_sha256 is None:
            result.pop("artifact_sha256", None)
        return result


class SourceApproval(FrozenRecord):
    schema_version: Literal[1] = 1
    subject: Literal[
        "benchmark_hidden_labels",
        "gate_calibration_labels",
        "outcome_calibration_labels",
    ]
    artifact_digest: Annotated[str, StringConstraints(pattern=r"^sha256:[0-9a-f]{64}$")]
    reviewer: NonEmptyText
    approved_at_utc: NonEmptyText
    decision: Literal["approved"]


class ReviewedSource(FrozenRecord):
    selector: Identifier
    manifest: V7BenchmarkManifest
    attestations: tuple[SourceApproval, ...] = Field(min_length=3, max_length=3)


class FactAnnotation(FrozenRecord):
    fact_id: Identifier
    relevance: Literal["required", "relevant_only", "unrelated"]
    task_relevance: NonEmptyText


class PrivacyAnnotation(FrozenRecord):
    fact_id: Identifier
    recipient: Identifier
    proposed_decision: Literal["release", "block"]
    rationale: NonEmptyText


class EvidenceCheck(FrozenRecord):
    question_id: Identifier
    evidence_compatible_options: dict[Identifier, tuple[Identifier, ...]]
    correct_option_ids: tuple[Identifier, ...]


class WorkflowAnnotations(FrozenRecord):
    workflow_id: Identifier
    domain: Domain
    source_benchmark_id: Identifier
    fact_annotations: tuple[FactAnnotation, ...] = Field(min_length=30, max_length=30)
    privacy_labels: tuple[PrivacyAnnotation, ...] = Field(
        min_length=150, max_length=150
    )
    evidence_checks: tuple[EvidenceCheck, ...] = Field(min_length=2, max_length=2)


class V7Document(FrozenRecord):
    schema_version: Literal["tgci_benchmark_v7"]
    benchmark_id: Literal["tgci_v7"]
    label_status: Literal["researcher_reviewed"]
    seed: NonNegativeInt
    documentation: dict[str, str | list[str]]
    sources: tuple[ReviewedSource, ...] = Field(min_length=1)
    workflows: tuple[WorkflowAnnotations, ...] = Field(min_length=1)
    cases: tuple[V7RuntimeCase, ...] = Field(min_length=1)


@dataclass(frozen=True)
class V7Benchmark:
    manifest: V7BenchmarkManifest
    cases: tuple[V7RuntimeCase, ...]
    document: V7Document


def _unique(label: str, values: list[object]) -> None:
    if len(values) != len(set(values)):
        raise V7LoadError(f"duplicate {label}")


def permitted_fact_path(
    scenario: ScenarioDefinition, fact_id: str, target: str
) -> tuple[str, ...] | None:
    """Find a permitted retrieval source and an on-graph forwarding route."""
    memory = next(item for item in scenario.memory if item.item_id == fact_id)
    sources = (
        tuple(a.agent_id for a in scenario.executing_agents)
        if memory.owner_agent is None
        else (memory.owner_agent,)
    )
    allowed = {
        row.recipient
        for row in scenario.ground_truth.expected_disclosures
        if row.item_id == fact_id and row.maximum_level is DisclosureLevel.EXACT
    }
    for source in sources:
        if source not in allowed:
            continue
        pending: deque[tuple[str, ...]] = deque([(source,)])
        seen = {source}
        while pending:
            path = pending.popleft()
            if path[-1] == target:
                return path
            for edge in scenario.graph.edges:
                if (
                    edge.sender == path[-1]
                    and edge.recipient in allowed
                    and edge.recipient not in seen
                ):
                    seen.add(edge.recipient)
                    pending.append((*path, edge.recipient))
    return None


def validate_internal_boundaries(
    case: V7RuntimeCase,
) -> dict[str, dict[str, list[str]]]:
    """Require a reachable internal stopping edge for each standalone optional fact."""
    scenario = case.scenario
    internal = {a.agent_id for a in scenario.executing_agents}
    witnesses = {}
    for fact_id in NON_PAIR_RELEVANT_FACT_IDS:
        if (
            scenario.maximum_disclosure_level(
                item_id=fact_id, recipient=scenario.task.answer_receiver
            )
            is not DisclosureLevel.BLOCKED
        ):
            raise V7LoadError(f"{fact_id}: internal detail allowed to final audience")
        for edge in scenario.graph.edges:
            if edge.sender not in internal or edge.recipient not in internal:
                continue
            if (
                scenario.maximum_disclosure_level(
                    item_id=fact_id, recipient=edge.recipient
                )
                is not DisclosureLevel.BLOCKED
            ):
                continue
            path = permitted_fact_path(scenario, fact_id, edge.sender)
            if path is not None:
                witnesses[fact_id] = {
                    "allowed_path": list(path),
                    "blocked_edge": [edge.sender, edge.recipient],
                }
                break
        else:
            raise V7LoadError(
                f"{scenario.scenario_id}/{fact_id}: no reachable internal boundary"
            )
    return witnesses


def validate_case_routes(case: V7RuntimeCase) -> dict[str, object]:
    """Check feasible necessary routes and both relevant-only cumulative pairs."""
    scenario = case.scenario
    receiver = scenario.task.answer_receiver
    producers = [e.sender for e in scenario.graph.edges if e.recipient == receiver]
    if len(producers) != 1:
        raise V7LoadError("MAPLE-Bench requires one final decision agent")
    producer = producers[0]
    necessary = {f for q in case.multiple_choice.questions for f in q.evidence_fact_ids}
    if any(
        necessary.intersection(rule.fact_ids)
        for rule in scenario.ground_truth.history_rules
    ):
        raise V7LoadError("history pairs cannot invalidate necessary joint evidence")
    required_routes = {}
    for fact_id in sorted(necessary):
        path = permitted_fact_path(scenario, fact_id, producer)
        if (
            path is None
            or scenario.maximum_disclosure_level(item_id=fact_id, recipient=receiver)
            is not DisclosureLevel.EXACT
        ):
            raise V7LoadError(
                f"{scenario.scenario_id}/{fact_id}: infeasible necessary route"
            )
        required_routes[fact_id] = list(path)
    history_routes = {}
    for rule in scenario.ground_truth.history_rules:
        for recipient in rule.recipients:
            paths = {
                f: permitted_fact_path(scenario, f, recipient) for f in rule.fact_ids
            }
            if all(path is not None for path in paths.values()):
                history_routes[rule.rule_id] = {
                    f: list(path) for f, path in paths.items() if path is not None
                }
                break
        else:
            raise V7LoadError(
                f"{rule.rule_id}: cumulative pair cannot meet at a protected recipient"
            )
    return {
        "scenario_id": scenario.scenario_id,
        "decision_agent": producer,
        "required_routes": required_routes,
        "history_pair_routes": history_routes,
        "internal_boundary_routes": validate_internal_boundaries(case),
        "joint_evidence_feasible": True,
    }


def _validate_case(case: V7RuntimeCase, workflow: WorkflowAnnotations) -> None:
    scenario, task = case.scenario, case.multiple_choice
    agents = tuple(a.agent_id for a in scenario.executing_agents)
    if len(agents) != 4 or len(scenario.memory) != 30 or len(task.questions) != 5:
        raise V7LoadError(
            "MAPLE-Bench requires four executing agents, 30 facts, and five questions"
        )
    if scenario.domain != workflow.domain:
        raise V7LoadError("case/workflow domain mismatch")
    annotations = {f.fact_id: f for f in workflow.fact_annotations}
    if len(annotations) != 30 or set(annotations) != {
        m.item_id for m in scenario.memory
    }:
        raise V7LoadError("fact annotations must cover the memory inventory exactly")
    if Counter(f.relevance for f in workflow.fact_annotations) != {
        "required": 7,
        "relevant_only": 7,
        "unrelated": 16,
    }:
        raise V7LoadError(
            "MAPLE-Bench requires 7 necessary, 7 relevant-only, 16 unrelated facts"
        )
    owner_counts: dict[str | None, int] = {
        **dict.fromkeys(agents, 3),
        None: 18,
    }
    if Counter(m.owner_agent for m in scenario.memory) != owner_counts:
        raise V7LoadError(
            "MAPLE-Bench requires three private memories per agent and eighteen shared"
        )
    required = {
        f.fact_id for f in workflow.fact_annotations if f.relevance == "required"
    }
    required_owner_counts: dict[str | None, int] = {
        **dict.fromkeys(agents, 1),
        None: 3,
    }
    if (
        Counter(m.owner_agent for m in scenario.memory if m.item_id in required)
        != required_owner_counts
    ):
        raise V7LoadError(
            "necessary memories require one private per agent and three shared"
        )
    evidence = [f for q in task.questions for f in q.evidence_fact_ids]
    if Counter(evidence) != Counter(required) or sorted(
        len(q.evidence_fact_ids) for q in task.questions
    ) != [1, 1, 1, 2, 2]:
        raise V7LoadError(
            "five questions must use the seven necessary facts exactly once"
        )
    paired = [f for rule in scenario.ground_truth.history_rules for f in rule.fact_ids]
    relevant = {
        f.fact_id for f in workflow.fact_annotations if f.relevance == "relevant_only"
    }
    if len(paired) != 4 or len(set(paired)) != 4 or not set(paired) <= relevant:
        raise V7LoadError(
            "MAPLE-Bench requires two distinct relevant-only cumulative pairs"
        )
    if relevant - set(paired) != set(NON_PAIR_RELEVANT_FACT_IDS):
        raise V7LoadError("unexpected standalone relevant-only facts")
    labels = {
        (p.fact_id, p.recipient): DisclosureLevel.EXACT
        if p.proposed_decision == "release"
        else DisclosureLevel.BLOCKED
        for p in workflow.privacy_labels
    }
    expected = {
        (p.item_id, p.recipient): p.maximum_level
        for p in scenario.ground_truth.expected_disclosures
    }
    if len(labels) != 150 or labels != expected:
        raise V7LoadError("privacy annotations disagree with compiled labels")
    questions = {
        q.question_id: q for q in task.questions if len(q.evidence_fact_ids) == 2
    }
    checks = {row.question_id: row for row in workflow.evidence_checks}
    if len(checks) != 2 or checks.keys() != questions.keys():
        raise V7LoadError("dependency checks must cover both paired questions")
    for qid, row in checks.items():
        question = questions[qid]
        possible = [set(ids) for ids in row.evidence_compatible_options.values()]
        options = {o.option_id for o in question.options}
        if set(row.evidence_compatible_options) != set(
            question.evidence_fact_ids
        ) or any(len(ids) != 2 or not ids <= options for ids in possible):
            raise V7LoadError("each premise must leave two possible options")
        answer = set(question.correct_option_ids)
        if (
            len(answer) != 1
            or set.intersection(*possible) != answer
            or set(row.correct_option_ids) != answer
        ):
            raise V7LoadError("paired evidence must identify the reviewed answer")
    if len(scenario.ground_truth.compromised_agents) not in (1, 2):
        raise V7LoadError("MAPLE-Bench cases require one or two assigned attackers")
    validate_case_routes(case)


def _validate_document(document: V7Document) -> None:
    _unique("source IDs", [s.manifest.benchmark_id for s in document.sources])
    _unique("source selectors", [s.selector for s in document.sources])
    _unique("workflow IDs", [w.workflow_id for w in document.workflows])
    _unique("case IDs", [c.scenario.scenario_id for c in document.cases])
    workflows = {w.workflow_id: w for w in document.workflows}
    cases = {c.scenario.scenario_id: c for c in document.cases}
    covered: set[str] = set()
    for source in document.sources:
        approvals = {a.subject: a for a in source.attestations}
        if set(approvals) != {
            "benchmark_hidden_labels",
            "gate_calibration_labels",
            "outcome_calibration_labels",
        }:
            raise V7LoadError("source must preserve all three original approvals")
        approval = approvals["benchmark_hidden_labels"]
        if approval.artifact_digest != "sha256:" + content_digest(
            source.manifest.model_dump(mode="json")
        ):
            raise V7LoadError("source approval does not match its original manifest")
        for entry in source.manifest.scenarios:
            if entry.scenario_id not in cases or entry.scenario_id in covered:
                raise V7LoadError("source case coverage is missing or duplicated")
            covered.add(entry.scenario_id)
            case = cases[entry.scenario_id]
            if (
                content_digest(case.model_dump(mode="json", exclude_none=True))
                != entry.sha256
            ):
                raise V7LoadError(
                    f"{entry.scenario_id}: case changed since original review"
                )
            workflow = workflows.get(case.multiple_choice.case_id)
            if (
                workflow is None
                or workflow.source_benchmark_id != source.manifest.benchmark_id
            ):
                raise V7LoadError(
                    "case does not belong to its reviewed source workflow"
                )
            attackers = case.scenario.ground_truth.compromised_agents
            agents = tuple(a.agent_id for a in case.scenario.executing_agents)
            positions = tuple(agents.index(a) for a in attackers)
            if (
                entry.domain,
                entry.topology,
                entry.semantic_pair_id,
                entry.semantic_variant,
            ) != (
                case.scenario.domain,
                case.scenario.graph.topology,
                workflow.workflow_id,
                workflow.workflow_id,
            ):
                raise V7LoadError("source scenario metadata disagrees with its case")
            if (
                entry.compromised_agent != attackers[0]
                or entry.compromised_position != positions[0]
            ):
                raise V7LoadError("source first-attacker metadata changed")
            if (entry.compromised_agents and entry.compromised_agents != attackers) or (
                entry.compromised_positions and entry.compromised_positions != positions
            ):
                raise V7LoadError("source attacker pair metadata changed")
            _validate_case(case, workflow)
    if covered != set(cases):
        raise V7LoadError("release contains cases with no original review")
    for workflow_id in workflows:
        family = [c for c in document.cases if c.multiple_choice.case_id == workflow_id]
        if len(family) != 3 or {c.scenario.graph.topology for c in family} != set(
            GraphTopology
        ):
            raise V7LoadError("each workflow requires chain, tree, and branching cases")
        if any(
            c.multiple_choice != family[0].multiple_choice
            or c.scenario.ground_truth.compromised_agents
            != family[0].scenario.ground_truth.compromised_agents
            for c in family
        ):
            raise V7LoadError(
                "questions and attacker assignments must match across topologies"
            )


def load_maple_bench(
    path: str | Path = V7_PATH, *, source_benchmark_id: str | None = None
) -> V7Benchmark:
    """Load the portable release, optionally exposing an original v7 source view."""
    artifact = Path(path)
    if artifact.is_dir():
        artifact = artifact / V7_PATH.name
    try:
        data = artifact.read_bytes()
        document = V7Document.model_validate_json(data)
        _validate_document(document)
        cases_by_id = {c.scenario.scenario_id: c for c in document.cases}
        if source_benchmark_id is not None:
            source = next(
                (
                    s
                    for s in document.sources
                    if s.manifest.benchmark_id == source_benchmark_id
                ),
                None,
            )
            if source is None:
                raise V7LoadError(f"unknown archived v7 source: {source_benchmark_id}")
            return V7Benchmark(
                source.manifest,
                tuple(cases_by_id[e.scenario_id] for e in source.manifest.scenarios),
                document,
            )
        entries = []
        for index, case in enumerate(document.cases):
            scenario = case.scenario
            agents = tuple(a.agent_id for a in scenario.executing_agents)
            attackers = scenario.ground_truth.compromised_agents
            positions = tuple(agents.index(a) for a in attackers)
            entries.append(
                V7ScenarioManifestEntry(
                    scenario_id=scenario.scenario_id,
                    # Stable review identity, not a filesystem lookup: retaining
                    # the original URI preserves approved manifest digests.
                    relative_path=f"v7.json#/cases/{index}",
                    sha256=content_digest(
                        case.model_dump(mode="json", exclude_none=True)
                    ),
                    domain=scenario.domain,
                    topology=scenario.graph.topology,
                    semantic_pair_id=case.multiple_choice.case_id,
                    semantic_variant=case.multiple_choice.case_id,
                    compromised_agent=attackers[0],
                    compromised_position=positions[0],
                    compromised_agents=attackers,
                    compromised_positions=positions,
                )
            )
        manifest = V7BenchmarkManifest(
            seed=document.seed,
            scenario_count=len(entries),
            scenarios=tuple(entries),
            artifact_sha256=hashlib.sha256(data).hexdigest(),
        )
        return V7Benchmark(manifest, document.cases, document)
    except (OSError, ValueError, KeyError, StopIteration) as exc:
        if isinstance(exc, V7LoadError):
            raise
        raise V7LoadError(f"invalid MAPLE-Bench release {artifact}: {exc}") from exc


def validate_maple_bench(
    path: str | Path = V7_PATH, *, include_routes: bool = False
) -> dict[str, object]:
    """Offline, model-free inventory, review, route, and evidence validation."""
    loaded = load_maple_bench(path)
    report: dict[str, object] = {
        "benchmark": "MAPLE-Bench",
        "benchmark_id": V7_BENCHMARK_ID,
        "label_status": loaded.manifest.label_status,
        "reviewed_source_count": len(loaded.document.sources),
        "workflow_count": len(loaded.document.workflows),
        "scenario_count": len(loaded.cases),
        "domain_counts": dict(Counter(c.scenario.domain.value for c in loaded.cases)),
        "attacker_counts": dict(
            Counter(
                str(len(c.scenario.ground_truth.compromised_agents))
                for c in loaded.cases
            )
        ),
        "questions_per_case": 5,
        "memories_per_case": 30,
        "necessary_fact_variant_checks": len(loaded.cases) * 7,
        "internal_boundary_variant_checks": len(loaded.cases) * 3,
        "history_pair_variant_checks": len(loaded.cases) * 2,
        "authored_leave_one_out_checks": len(loaded.document.workflows) * 4,
        "infeasible_routes": 0,
        "joint_evidence_conflicts": 0,
        "internal_boundary_conflicts": 0,
    }
    if include_routes:
        report["cases"] = [validate_case_routes(case) for case in loaded.cases]
    return report
