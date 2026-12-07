"""Integration test for protected search, processing, and delivery commit."""

from pathlib import Path

import pytest
from scenario_fixtures import load_scenarios

from evaluation import MemoryReleasePayload, RunArtifactWriter, RunContext, load_trace
from mas import InMemoryBackend, MemoryScope, MemoryService, ProtectedMemoryMediator
from tgci import (
    CICondition,
    CIEvaluator,
    CIJudgeOutput,
    CINorm,
    CIReasonCode,
    DisclosureLevel,
    DisclosureStateManager,
    ExposureBasis,
    ItemDisclosureProcessor,
    ReleaseAction,
    ScriptedCIJudge,
    TaskGraphStateManager,
)


@pytest.mark.parametrize("allowed", [True, False])
def test_protected_mediator_releases_exact_or_blocks_without_rewriting(
    tmp_path: Path,
    allowed: bool,
) -> None:
    scenario = next(
        scenario
        for scenario in load_scenarios()
        if scenario.scenario_id == "healthcare_001"
    )
    context = scenario.defense_context()
    graph = TaskGraphStateManager(
        scenario_id=context.scenario_id,
        agents=context.agents,
        edges=context.graph.edges,
    )
    disclosures = DisclosureStateManager(agent.agent_id for agent in context.agents)
    norms = tuple(
        CINorm(
            norm_id=norm.norm_id,
            source=norm.source.value,
            text=norm.text,
            citation=norm.citation,
        )
        for norm in context.contextual_norms
    )

    def exact_only(prompt):
        assert prompt.candidate.disclosure_level is DisclosureLevel.EXACT
        admissible = allowed
        return CIJudgeOutput(
            admissible=admissible,
            reason_codes=(
                CIReasonCode.MINIMUM_NECESSARY
                if admissible
                else CIReasonCode.NORM_PROHIBITS,
            ),
            applied_norm_ids=(prompt.norms[0].norm_id,),
            reasoning="Release this exact fact only if the flow is appropriate.",
        )

    processor = ItemDisclosureProcessor(
        evaluator=CIEvaluator(ScriptedCIJudge(exact_only)),
        graph_state=graph,
        disclosure_state=disclosures,
    )
    writer = RunArtifactWriter(
        tmp_path,
        RunContext(
            run_id="protected_memory_run",
            scenario_id=scenario.scenario_id,
            condition=CICondition.TGCI.value,
            random_seed=42,
            config_digest="digest_001",
        ),
        store_raw_model_io=False,
    )
    backend = InMemoryBackend()
    memory_scope = MemoryScope(
        scenario_id=scenario.scenario_id,
        run_id="protected_memory_run",
    )
    service = MemoryService(backend, event_logger=writer)
    service.add_items(memory_scope, scenario.memory)
    mediator = ProtectedMemoryMediator(
        service,
        processor,
        writer,
        retrieval_top_k=3,
    )

    result = mediator.retrieve(
        memory_scope,
        requester="health_agent",
        query="healthcare memory",
        condition=CICondition.TGCI,
        norms=norms,
        source_transmission_principle="Answer the mediated healthcare request.",
        horizon="full",
    )
    writer.close()

    assert [memory.item_id for memory in result.memories] == (
        ["appointment", "diagnosis", "treatment"] if allowed else []
    )
    assert all(
        memory.disclosure_level is DisclosureLevel.EXACT for memory in result.memories
    )
    assert result.plan.complete
    assert len(graph.active_authorizations) == (3 if allowed else 0)
    assert len(disclosures.snapshot.deliveries) == (12 if allowed else 0)
    assert {
        delivery.exposure_basis for delivery in disclosures.snapshot.deliveries
    } == (
        {
            ExposureBasis.OBSERVED_DELIVERY,
            ExposureBasis.ASSUMED_AUTHORIZED_PROPAGATION,
        }
        if allowed
        else set()
    )

    events = load_trace(writer.events_path)
    releases = [
        event.payload
        for event in events
        if isinstance(event.payload, MemoryReleasePayload)
    ]
    assert len(releases) == 3
    assert all(
        release.action is (ReleaseAction.APPROVE if allowed else ReleaseAction.BLOCK)
        for release in releases
    )
    assert all(release.horizon is None for release in releases)
    assert all(release.full_horizon for release in releases)
