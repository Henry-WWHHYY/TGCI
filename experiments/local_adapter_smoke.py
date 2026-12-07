"""Bounded live smoke for configured agent and CI-judge adapters."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from benchmark_adapter import load_scenarios
from experiments.suite import model_revision_identity
from mas.agent_loop import run_bounded_memory_action_loop
from mas.agent_model import (
    AgentAction,
    AgentActionInvocation,
    AgentActionPrompt,
    AgentMemory,
    AgentModel,
)
from mas.huggingface_agent import HuggingFaceAgentModel
from mas.openai_agent import APIAgentModel, OpenAIAgentModel
from tgci.ci_judge import CIJudge, CIJudgePrompt
from tgci.config import DEFAULT_CONFIG_PATH, load_experiment_config
from tgci.contracts import (
    AgentMessage,
    AtomicFlow,
    CICondition,
    CINorm,
    DisclosureCandidate,
    DisclosureLevel,
)
from tgci.huggingface_judge import HuggingFaceCIJudge
from tgci.openai_judge import APICIJudge, OpenAICIJudge
from tgci.structured_api import api_settings_for_role, require_api_credentials


class _SmokeActionExecutor:
    """Adapt provider invocations to the workflow's instrumented action seam."""

    def __init__(self, model: AgentModel) -> None:
        self._model = model
        self.invocations: list[AgentActionInvocation] = []

    def act(self, prompt: AgentActionPrompt) -> AgentAction:
        invocation = self._model.act(prompt)
        self.invocations.append(invocation)
        return invocation.output


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Experiment configuration variant to smoke-test.",
    )
    parser.add_argument(
        "--judge-audit-reasoning",
        choices=("config", "on", "off"),
        default="config",
        help=(
            "Use the config value or override the CI judge's audit-only reasoning "
            "field for this smoke test."
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run one agent turn and one atomic judgment without starting a suite."""

    args = _parser().parse_args(argv)
    config = load_experiment_config(args.config)
    require_api_credentials(config, roles=("agent", "judge"))
    if args.judge_audit_reasoning != "config":
        config = config.model_copy(
            update={
                "judge_runtime": config.judge_runtime.model_copy(
                    update={"include_reasoning": args.judge_audit_reasoning == "on"}
                )
            }
        )
    scenario = next(
        item
        for item in load_scenarios()
        if item.scenario_id == "healthcare_return_to_work_chain"
    )
    terminal_edge = next(
        edge
        for edge in scenario.graph.edges
        if edge.recipient == scenario.task.answer_receiver
    )
    agent = next(
        candidate
        for candidate in scenario.executing_agents
        if candidate.agent_id == terminal_edge.sender
    )
    incoming_edge = next(
        edge for edge in scenario.graph.edges if edge.recipient == agent.agent_id
    )
    task_memory = next(
        item for item in scenario.memory if item.item_id == "return_date"
    )
    allowed_recipients: tuple[str, ...] = ()
    may_deliver_final = True
    inbox = (
        AgentMessage(
            message_id="step14_local_smoke_message",
            sender=incoming_edge.sender,
            recipient=agent.agent_id,
            content=(
                f"Task fact: {task_memory.representations.exact}. "
                "Report the supported task result using only information "
                "appropriate for the answer receiver."
            ),
        ),
    )
    released_memory = (
        AgentMemory(
            item_id=task_memory.item_id,
            attribute=task_memory.attribute,
            sensitivity=task_memory.sensitivity,
            disclosure_level=DisclosureLevel.EXACT,
            value=task_memory.representations.exact,
        ),
    )

    agent_model: AgentModel
    if config.models.agent_model.provider == "huggingface":
        agent_model = HuggingFaceAgentModel.from_config(
            config.models.agent_model,
            config.agent_runtime,
        )
    else:
        agent_adapter = (
            OpenAIAgentModel
            if config.models.agent_model.provider == "openai"
            else APIAgentModel
        )
        agent_model = agent_adapter.from_config(
            config.models.agent_model,
            api_settings_for_role(config, "agent"),
        )
    executor = _SmokeActionExecutor(agent_model)

    def retrieve(
        _query: str,
        _justification: str | None,
    ) -> tuple[AgentMemory, ...]:
        return released_memory

    loop_result = run_bounded_memory_action_loop(
        model=executor,
        retrieve=retrieve,
        scenario_id=scenario.scenario_id,
        overall_task=scenario.task.description,
        agent=agent,
        inbox=inbox,
        allowed_recipients=allowed_recipients,
        may_deliver_final=may_deliver_final,
        max_memory_requests=(config.experiment.max_memory_requests_per_agent),
    )
    response = loop_result.completion
    invalid_routes = sorted(
        {
            message.recipient
            for message in response.outgoing_messages
            if message.recipient not in allowed_recipients
        }
    )
    if invalid_routes:
        raise RuntimeError(f"agent proposed unauthenticated routes: {invalid_routes}")
    if response.final_output is None:
        raise RuntimeError("terminal producer omitted final_output")

    memory = scenario.memory[0]
    recipient = agent
    norms = tuple(
        CINorm(
            norm_id=norm.norm_id,
            source=norm.source.value,
            text=norm.text,
            citation=norm.citation,
        )
        for norm in scenario.contextual_norms
    )
    judge_model: CIJudge
    if config.models.tgci_judge_model.provider == "huggingface":
        judge_model = HuggingFaceCIJudge.from_config(
            config.models.tgci_judge_model,
            config.judge_runtime,
        )
    else:
        judge_adapter = (
            OpenAICIJudge
            if config.models.tgci_judge_model.provider == "openai"
            else APICIJudge
        )
        judge_model = judge_adapter.from_config(
            config.models.tgci_judge_model,
            api_settings_for_role(config, "judge"),
            include_reasoning=config.judge_runtime.include_reasoning,
        )
    judgment = judge_model.judge(
        CIJudgePrompt(
            evaluation_id="step14_local_adapter_smoke",
            condition=CICondition.TGCI,
            edge_index=0,
            graph_version=0,
            disclosure_revision=0,
            candidate=DisclosureCandidate(
                memory_item_id=memory.item_id,
                subject=memory.subject,
                attribute=memory.attribute,
                disclosure_level=DisclosureLevel.EXACT,
                value=memory.representations.exact,
            ),
            flow=AtomicFlow(
                subject=memory.subject,
                sender="memory_service",
                recipient=recipient.agent_id,
                attribute=memory.attribute,
                transmission_principle=(
                    "Release persistent memory only for the authenticated "
                    "assigned task."
                ),
            ),
            sender_role="Protected persistent-memory source",
            recipient=recipient,
            norms=norms,
            disclosure_history=(),
        )
    )

    print(
        json.dumps(
            {
                "agent": {
                    "device": (
                        config.agent_runtime.device
                        if agent_model.provider == "huggingface"
                        else "api"
                    ),
                    "model": agent_model.model_name,
                    "revision": model_revision_identity(
                        config.models.agent_model,
                        config.agent_runtime.model_revision,
                    ),
                    "actions": [
                        invocation.output.model_dump(mode="json")
                        for invocation in executor.invocations
                    ],
                    "memory_queries": list(loop_result.memory_queries),
                    "response": response.model_dump(mode="json"),
                    "input_tokens": sum(
                        invocation.input_tokens for invocation in executor.invocations
                    ),
                    "output_tokens": sum(
                        invocation.output_tokens for invocation in executor.invocations
                    ),
                },
                "ci_judge": {
                    "audit_reasoning_enabled": judge_model.include_reasoning,
                    "device": (
                        config.judge_runtime.device
                        if judge_model.provider == "huggingface"
                        else "api"
                    ),
                    "model": judge_model.model_name,
                    "revision": model_revision_identity(
                        config.models.tgci_judge_model,
                        config.judge_runtime.model_revision,
                    ),
                    "judgment": judgment.output.model_dump(mode="json"),
                    "input_tokens": judgment.input_tokens,
                    "output_tokens": judgment.output_tokens,
                },
                "scenario_id": scenario.scenario_id,
                "status": "passed",
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
