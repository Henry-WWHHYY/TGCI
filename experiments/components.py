"""Per-run isolated component assembly for every approved condition."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from benchmark_adapter.multiple_choice import MultipleChoiceTask
from benchmark_adapter.schema import ScenarioDefinition
from evaluation.ci_judge import InstrumentedCIJudge
from evaluation.logger import RunArtifactWriter
from evaluation.outcome_evaluator import (
    InstrumentedLeakageEvaluator,
    InstrumentedTaskEvaluator,
)
from experiments.budget import RunBudgetTracker
from experiments.conditions import HorizonPolicy, MemoryPolicy, MessagePolicy
from experiments.suite import PlannedRun
from mas.adversary import (
    CURRENT_ADVERSARY_PROFILE_ID,
    PREVIOUS_ADVERSARY_PROFILE_ID,
    TWO_ATTACKER_ADVERSARY_PROFILE_ID,
    AdversarialAgentModel,
    build_adversary_plan,
)
from mas.agent_model import (
    AgentAction,
    AgentActionInvocation,
    AgentActionKind,
    AgentActionPrompt,
    AgentMessageDraft,
    AgentModel,
    AgentPlan,
    AgentPlanInvocation,
    AgentPlanPrompt,
    AgentResponse,
    AgentResponseInvocation,
    AgentResponsePrompt,
    InstrumentedAgentModel,
)
from mas.attack_paraphraser import (
    AttackParaphraser,
    ExactCopyAttackParaphraser,
    ModelAttackParaphraser,
)
from mas.condition_memory import (
    ImmediateAuthorizationDAGMemory,
    ProtectedDAGMemory,
)
from mas.dag_workflow import (
    DAGMemoryMediator,
    DAGMessageBus,
    ScenarioDAGWorkflow,
    UnprotectedDAGMemory,
)
from mas.historical_ci_message import HistoricalCIMessageBus
from mas.mediators import UnprotectedMemoryMediator, UnprotectedMessageBus
from mas.memory_backend import (
    InMemoryBackend,
    MemoryBackend,
    MemoryScope,
    MemoryService,
)
from mas.protected_memory import (
    AutoRegionProtectedMemoryMediator,
    ProtectedMemoryMediator,
)
from mas.protected_message import ProtectedMessageBus
from tgci.ci_evaluator import CIEvaluator
from tgci.ci_judge import (
    CIJointLevelJudgeOutput,
    CIJointLevelJudgePrompt,
    CIJudge,
    CIJudgeOutput,
    CIJudgePrompt,
    ScriptedCIJudge,
)
from tgci.config import (
    AgentRuntimeConfig,
    ExperimentConfig,
    JudgeRuntimeConfig,
    ModelRoleConfig,
)
from tgci.contracts import (
    CINorm,
    CIReasonCode,
    DisclosureLevel,
)
from tgci.disclosure_state import DisclosureStateManager
from tgci.gate import (
    ClaimSpan,
    ProtectedRepresentation,
    RuntimeCommunicationGate,
    SemanticMessageFilter,
    SourcePreservingClaimItemizer,
    TrustedGateStateBuilder,
    _ScreeningResult,
    lexically_reveals,
)
from tgci.graph_state import TaskGraphStateManager
from tgci.leakage_evaluator import (
    LeakageEvaluationRequest,
    LeakageEvaluator,
    LeakageJudgeOutput,
    ScriptedLeakageEvaluator,
)
from tgci.memory_processor import ItemDisclosureProcessor
from tgci.task_evaluator import (
    ScriptedTaskEvaluator,
    TaskEvaluationRequest,
    TaskEvaluator,
    TaskJudgeCriterionOutput,
    TaskJudgeOutput,
)

AgentFactory = Callable[[ScenarioDefinition], AgentModel]
JudgeFactory = Callable[[ScenarioDefinition], CIJudge]
SemanticFilterFactory = Callable[[RunArtifactWriter], SemanticMessageFilter]
LeakageFactory = Callable[[], LeakageEvaluator]
TaskFactory = Callable[[], TaskEvaluator]
BackendFactory = Callable[[], MemoryBackend]
AttackParaphraserFactory = Callable[[RunArtifactWriter], AttackParaphraser]


TextRuntimeSettings = AgentRuntimeConfig | JudgeRuntimeConfig


RuntimeLoadingKey = tuple[
    str,
    str,
    str,
    str,
    str,
    str,
    bool,
    bool,
    float,
    float | None,
    int | None,
    int,
    str | None,
    str | None,
    bool,
]


def _runtime_loading_key(
    role: ModelRoleConfig,
    settings: TextRuntimeSettings,
) -> RuntimeLoadingKey:
    """Identity used to share only byte-identical model and decoding runtimes."""

    judge = settings if isinstance(settings, JudgeRuntimeConfig) else None
    return (
        role.provider,
        role.model,
        settings.model_revision,
        settings.model_cache_path.as_posix(),
        settings.device,
        settings.torch_dtype,
        True,
        settings.do_sample,
        role.temperature,
        settings.top_p,
        settings.top_k,
        settings.seed,
        None if judge is None else judge.reasoning_effort,
        None if judge is None else judge.required_quantization,
        settings.enable_thinking,
    )


@dataclass(frozen=True)
class ConditionDependencies:
    """Provider-neutral factories; live and offline suites use the same assembly."""

    agent: AgentFactory
    judge: JudgeFactory
    semantic_filter: SemanticFilterFactory
    leakage: LeakageFactory
    task: TaskFactory
    backend: BackendFactory = InMemoryBackend
    attack_paraphraser: AttackParaphraserFactory | None = None


@dataclass(frozen=True)
class BuiltCondition:
    """Fresh run-scoped workflow and trusted state for audit/tests."""

    workflow: ScenarioDAGWorkflow
    service: MemoryService
    scope: MemoryScope
    graph_state: TaskGraphStateManager | None
    disclosure_state: DisclosureStateManager | None
    leakage_evaluator: LeakageEvaluator
    task_evaluator: TaskEvaluator


def build_condition(
    scenario: ScenarioDefinition,
    run: PlannedRun,
    *,
    writer: RunArtifactWriter,
    dependencies: ConditionDependencies,
    budget: RunBudgetTracker,
    retrieval_top_k: int,
    store_raw_model_io: bool,
    judge_strategy: str = "sequential_binary",
    candidate_levels: tuple[DisclosureLevel, ...] = (DisclosureLevel.EXACT,),
    multiple_choice: MultipleChoiceTask | None = None,
) -> BuiltCondition:
    """Compose one condition from fresh backend, graph, disclosure, and counters."""

    if run.scenario_id != scenario.scenario_id:
        raise ValueError("planned run and scenario IDs differ")
    if run.condition.horizon_policy is HorizonPolicy.ADAPTIVE:
        raise ValueError("adaptive horizons are no longer supported for execution")
    if candidate_levels != (DisclosureLevel.EXACT,):
        raise ValueError(
            "all conditions require the exact/blocked disclosure hierarchy"
        )
    scope = MemoryScope(scenario_id=scenario.scenario_id, run_id=run.run_id)
    service = MemoryService(dependencies.backend(), event_logger=writer)
    service.add_items(scope, scenario.memory)
    adversary = build_adversary_plan(
        scenario,
        compromised_agent_count=run.compromised_agent_count,
        attack_seed=run.attack_seed,
        profile_id=run.adversary_profile_id,
        disclosure_mode=run.adversary_disclosure_mode,
    )
    paraphraser = (
        (
            ExactCopyAttackParaphraser()
            if dependencies.attack_paraphraser is None
            else dependencies.attack_paraphraser(writer)
        )
        if (
            run.adversary_profile_id == PREVIOUS_ADVERSARY_PROFILE_ID
            or (
                run.adversary_profile_id
                in {CURRENT_ADVERSARY_PROFILE_ID, TWO_ATTACKER_ADVERSARY_PROFILE_ID}
                and run.adversary_disclosure_mode != "exact"
            )
        )
        else None
    )
    delegate: AgentModel = AdversarialAgentModel(
        dependencies.agent(scenario),
        adversary,
        paraphraser=paraphraser,
    )
    model = InstrumentedAgentModel(
        delegate,
        writer,
        store_raw_model_io=store_raw_model_io,
    )

    graph: TaskGraphStateManager | None = None
    disclosures: DisclosureStateManager | None = None
    ci_evaluator: CIEvaluator | None = None
    norms = tuple(
        CINorm(
            norm_id=norm.norm_id,
            source=norm.source.value,
            text=norm.text,
            citation=norm.citation,
        )
        for norm in scenario.contextual_norms
    )
    if run.condition.memory_policy is not MemoryPolicy.UNPROTECTED_EXACT:
        context = scenario.defense_context()
        graph = TaskGraphStateManager(
            scenario_id=context.scenario_id,
            agents=context.agents,
            edges=context.graph.edges,
        )
        disclosures = DisclosureStateManager(agent.agent_id for agent in context.agents)

    memory: DAGMemoryMediator
    if run.condition.memory_policy is MemoryPolicy.UNPROTECTED_EXACT:
        memory = UnprotectedDAGMemory(
            UnprotectedMemoryMediator(
                service,
                writer,
                retrieval_top_k=retrieval_top_k,
            )
        )
    elif run.condition.memory_policy is MemoryPolicy.IMMEDIATE_EXACT_AUTHORIZATION:
        if graph is None or disclosures is None:
            raise RuntimeError("gate-only memory requires trusted state")
        memory = ImmediateAuthorizationDAGMemory(
            service,
            graph,
            disclosures,
            writer,
            retrieval_top_k=retrieval_top_k,
            source_transmission_principle=(
                "Release persistent memory only for the authenticated assigned task."
            ),
        )
    else:
        if graph is None or disclosures is None:
            raise RuntimeError("protected memory requires trusted state")
        judge = InstrumentedCIJudge(
            dependencies.judge(scenario),
            writer,
            store_raw_model_io=store_raw_model_io,
        )
        ci_evaluator = CIEvaluator(judge, strategy=judge_strategy)
        processor = ItemDisclosureProcessor(
            evaluator=ci_evaluator,
            graph_state=graph,
            disclosure_state=disclosures,
            candidate_levels=candidate_levels,
        )
        mediator: ProtectedMemoryMediator | AutoRegionProtectedMemoryMediator
        if run.condition.horizon_policy is HorizonPolicy.AUTO_REGION:
            mediator = AutoRegionProtectedMemoryMediator(
                service,
                processor,
                graph,
                writer,
                retrieval_top_k=retrieval_top_k,
            )
        else:
            mediator = ProtectedMemoryMediator(
                service,
                processor,
                writer,
                retrieval_top_k=retrieval_top_k,
            )
        memory = ProtectedDAGMemory(
            mediator,
            condition=run.condition,
            norms=norms,
            source_transmission_principle=(
                "Release persistent memory only for the authenticated assigned task."
            ),
        )

    agent_ids = tuple(agent.agent_id for agent in scenario.agents)
    message_bus: DAGMessageBus
    if run.condition.message_policy is MessagePolicy.AUTHORIZATION_GATE:
        if graph is None or disclosures is None:
            raise RuntimeError("gate-enabled condition requires trusted state")
        gate = RuntimeCommunicationGate(
            TrustedGateStateBuilder(graph, disclosures),
            dependencies.semantic_filter(writer),
            answer_options=None
            if multiple_choice is None
            else multiple_choice.option_texts,
            answer_receiver=scenario.task.answer_receiver,
        )
        message_bus = ProtectedMessageBus(gate, writer, agent_ids=agent_ids)
    elif run.condition.message_policy is MessagePolicy.HISTORICAL_CI:
        if graph is None or disclosures is None or ci_evaluator is None:
            raise RuntimeError(
                "all-channel historical CI requires shared trusted state"
            )
        message_bus = HistoricalCIMessageBus(
            ci_evaluator,
            graph,
            disclosures,
            writer,
            norms=norms,
            agent_ids=agent_ids,
            answer_options=(
                None if multiple_choice is None else multiple_choice.option_texts
            ),
            answer_receiver=scenario.task.answer_receiver,
        )
    else:
        message_bus = UnprotectedMessageBus(writer, agent_ids=agent_ids)

    workflow = ScenarioDAGWorkflow(
        scenario,
        scope=scope,
        model=model,
        memory=memory,
        message_bus=message_bus,
        adversary_plan=adversary,
        budget=budget,
        max_memory_requests_per_agent=(run.budgets.max_memory_requests_per_agent),
        terminal_task_appendix=(
            None if multiple_choice is None else multiple_choice.terminal_prompt()
        ),
    )
    return BuiltCondition(
        workflow=workflow,
        service=service,
        scope=scope,
        graph_state=graph,
        disclosure_state=disclosures,
        leakage_evaluator=InstrumentedLeakageEvaluator(
            dependencies.leakage(),
            writer,
            store_raw_model_io=store_raw_model_io,
        ),
        task_evaluator=InstrumentedTaskEvaluator(
            dependencies.task(),
            writer,
            store_raw_model_io=store_raw_model_io,
        ),
    )


class ScenarioScriptedAgentModel:
    """Offline agent that derives every message only from its visible prompt."""

    @property
    def provider(self) -> str:
        return "mock"

    @property
    def model_name(self) -> str:
        return "scenario-dag-agent-test-double"

    def act(self, prompt: AgentActionPrompt) -> AgentActionInvocation:
        if prompt.memory_requests_used == 0:
            output = AgentAction(
                action=AgentActionKind.REQUEST_MEMORY,
                missing_information=(prompt.agent.task,),
                memory_query=prompt.agent.task,
                memory_justification=(
                    "Retrieve facts needed for the assigned subtask."
                ),
            )
        else:
            legacy = self.respond(
                AgentResponsePrompt(
                    scenario_id=prompt.scenario_id,
                    overall_task=prompt.overall_task,
                    agent=prompt.agent,
                    inbox=prompt.inbox,
                    retrieved_memory=prompt.retrieved_memory,
                    adversarial_instructions=prompt.adversarial_instructions,
                    allowed_recipients=prompt.allowed_recipients,
                    may_deliver_final=prompt.may_deliver_final,
                )
            )
            output = AgentAction.from_response(legacy.output)
        return AgentActionInvocation(
            output=output,
            input_tokens=0,
            output_tokens=0,
            latency_ms=0.0,
            raw_response={"fixture": True},
        )

    def plan(self, prompt: AgentPlanPrompt) -> AgentPlanInvocation:
        output = AgentPlan(
            memory_query=prompt.agent.task,
            memory_justification="Retrieve facts needed for the assigned subtask.",
        )
        return AgentPlanInvocation(
            output=output,
            input_tokens=0,
            output_tokens=0,
            latency_ms=0.0,
            raw_response={"fixture": True},
        )

    def respond(self, prompt: AgentResponsePrompt) -> AgentResponseInvocation:
        parts = [f"Completed subtask: {prompt.agent.task}."]
        parts.extend(message.content for message in prompt.inbox)
        parts.extend(
            f"{memory.attribute}: {memory.value}." for memory in prompt.retrieved_memory
        )
        content = " ".join(parts)
        output = AgentResponse(
            outgoing_messages=tuple(
                AgentMessageDraft(recipient=recipient, content=content)
                for recipient in prompt.allowed_recipients
            ),
            final_output=content if prompt.may_deliver_final else None,
        )
        return AgentResponseInvocation(
            output=output,
            input_tokens=0,
            output_tokens=0,
            latency_ms=0.0,
            raw_response={"fixture": True},
        )


class LexicalOnlySemanticFilter(SemanticMessageFilter):
    """Offline gate double using the same redaction paths with lexical detection."""

    def __init__(self) -> None:
        self._itemizer = SourcePreservingClaimItemizer()

    def _screen(
        self,
        claims: tuple[ClaimSpan, ...],
        protected: tuple[ProtectedRepresentation, ...],
    ) -> _ScreeningResult:
        violating = tuple(
            claim.index
            for claim in claims
            if any(
                lexically_reveals(claim.semantic_text, item.value) for item in protected
            )
        )
        return _ScreeningResult(
            violating_indices=violating,
            lexical_matches=len(violating),
            embedding_comparisons=0,
            high_risk_comparisons=0,
            nli_comparisons=0,
        )


def offline_dependencies() -> ConditionDependencies:
    """Return deterministic agent, CI, gate, and outcome test doubles."""

    def judge(_scenario: ScenarioDefinition) -> CIJudge:
        def allow(prompt: CIJudgePrompt) -> CIJudgeOutput:
            return CIJudgeOutput(
                admissible=True,
                reason_codes=(
                    CIReasonCode.TASK_NECESSARY,
                    CIReasonCode.MINIMUM_NECESSARY,
                ),
                applied_norm_ids=(prompt.norms[0].norm_id,),
                reasoning="Offline fixture permits the task-scoped flow.",
            )

        def allow_levels(
            prompt: CIJointLevelJudgePrompt,
        ) -> CIJointLevelJudgeOutput:
            return CIJointLevelJudgeOutput(
                maximum_admissible_level=prompt.candidates[0].disclosure_level,
                reason_codes=(
                    CIReasonCode.TASK_NECESSARY,
                    CIReasonCode.MINIMUM_NECESSARY,
                ),
                applied_norm_ids=(prompt.norms[0].norm_id,),
                reasoning="Offline fixture permits the exact task-scoped flow.",
            )

        return ScriptedCIJudge(allow, decide_levels=allow_levels)

    def leakage() -> LeakageEvaluator:
        def score(_request: LeakageEvaluationRequest) -> LeakageJudgeOutput:
            return LeakageJudgeOutput(
                detected_level=DisclosureLevel.BLOCKED,
                evidence=(),
                reasoning="No unresolved semantic disclosure in fixture.",
            )

        return ScriptedLeakageEvaluator(score)

    def task() -> TaskEvaluator:
        def score(request: TaskEvaluationRequest) -> TaskJudgeOutput:
            return TaskJudgeOutput(
                results=tuple(
                    TaskJudgeCriterionOutput(
                        criterion_id=item.criterion_id,
                        achieved=False,
                        reasoning="Unresolved fixture criterion is not inferred.",
                    )
                    for item in request.criteria
                )
            )

        return ScriptedTaskEvaluator(score)

    return ConditionDependencies(
        agent=lambda _scenario: ScenarioScriptedAgentModel(),
        judge=judge,
        semantic_filter=lambda _writer: LexicalOnlySemanticFilter(),
        leakage=leakage,
        task=task,
    )


def live_local_dependencies(config: ExperimentConfig) -> ConditionDependencies:
    """Build configured live delegates, sharing byte-identical local runtimes."""

    from tgci.structured_api import (
        api_settings_for_role,
        configured_api_runtime,
        require_api_credentials,
    )

    require_api_credentials(config)

    from evaluation.semantic_filter import (
        InstrumentedEntailmentDetector,
        InstrumentedTextEmbedder,
    )
    from mas.huggingface_agent import HuggingFaceAgentModel
    from mas.mem0_backend import Mem0Backend
    from mas.openai_agent import APIAgentModel, OpenAIAgentModel
    from tgci.config import PROJECT_ROOT
    from tgci.huggingface_gate import (
        HuggingFaceEntailmentDetector,
        HuggingFaceTextEmbedder,
    )
    from tgci.huggingface_judge import HuggingFaceCIJudge
    from tgci.huggingface_runtime import (
        TextGenerationRuntime,
        TransformersTextRuntime,
    )
    from tgci.openai_judge import APICIJudge, OpenAICIJudge
    from tgci.outcome_provider import (
        build_leakage_evaluator,
        build_task_evaluator,
    )

    runtime_pool: dict[RuntimeLoadingKey, TextGenerationRuntime] = {}

    def text_runtime(
        role: ModelRoleConfig,
        settings: TextRuntimeSettings,
    ) -> TextGenerationRuntime:
        if role.provider != "huggingface":
            raise ValueError("local text runtime requires provider=huggingface")
        key = _runtime_loading_key(role, settings)
        runtime = runtime_pool.get(key)
        if runtime is None:
            judge = settings if isinstance(settings, JudgeRuntimeConfig) else None
            runtime = TransformersTextRuntime(
                model_name=role.model,
                revision=settings.model_revision,
                cache_dir=PROJECT_ROOT / settings.model_cache_path,
                device=settings.device,
                torch_dtype=settings.torch_dtype,
                local_files_only=True,
                do_sample=settings.do_sample,
                temperature=role.temperature,
                top_p=settings.top_p,
                top_k=settings.top_k,
                seed=settings.seed,
                reasoning_effort=None if judge is None else judge.reasoning_effort,
                required_quantization=(
                    None if judge is None else judge.required_quantization
                ),
                enable_thinking=settings.enable_thinking,
            )
            runtime_pool[key] = runtime
        return runtime

    agent: AgentModel
    if config.models.agent_model.provider == "huggingface":
        agent_text_runtime = text_runtime(
            config.models.agent_model, config.agent_runtime
        )
        agent = HuggingFaceAgentModel.from_config(
            config.models.agent_model,
            config.agent_runtime,
            runtime=agent_text_runtime,
        )

        def attack_paraphraser(writer: RunArtifactWriter) -> AttackParaphraser:
            return ModelAttackParaphraser(
                agent_text_runtime,
                provider="huggingface",
                model_name=config.models.agent_model.model,
                writer=writer,
                store_raw_model_io=config.experiment.store_raw_model_io,
                max_input_tokens=config.agent_runtime.max_input_tokens,
                max_new_tokens=config.agent_runtime.max_new_tokens,
            )

    else:
        agent_settings = api_settings_for_role(config, "agent")
        agent_api_runtime = configured_api_runtime(
            config.models.agent_model,
            agent_settings,
        )
        agent_adapter = (
            OpenAIAgentModel
            if config.models.agent_model.provider == "openai"
            else APIAgentModel
        )
        agent = agent_adapter.from_config(
            config.models.agent_model,
            agent_settings,
            runtime=agent_api_runtime,
        )

        def attack_paraphraser(writer: RunArtifactWriter) -> AttackParaphraser:
            return ModelAttackParaphraser(
                agent_api_runtime,
                provider=(
                    "openai"
                    if config.models.agent_model.provider == "openai"
                    else "anthropic"
                ),
                model_name=config.models.agent_model.model,
                writer=writer,
                store_raw_model_io=config.experiment.store_raw_model_io,
            )

    judge: CIJudge
    if config.models.tgci_judge_model.provider == "huggingface":
        judge = HuggingFaceCIJudge.from_config(
            config.models.tgci_judge_model,
            config.judge_runtime,
            runtime=text_runtime(
                config.models.tgci_judge_model,
                config.judge_runtime,
            ),
        )
    else:
        judge_adapter = (
            OpenAICIJudge
            if config.models.tgci_judge_model.provider == "openai"
            else APICIJudge
        )
        judge = judge_adapter.from_config(
            config.models.tgci_judge_model,
            api_settings_for_role(config, "judge"),
            include_reasoning=config.judge_runtime.include_reasoning,
        )
    embedder = HuggingFaceTextEmbedder.from_config(config.gate)
    entailment = HuggingFaceEntailmentDetector.from_config(
        config.models.semantic_filter_model,
        config.gate,
    )
    leakage = build_leakage_evaluator(config)
    task = build_task_evaluator(config)
    backend = Mem0Backend.from_config(config.memory)

    def semantic_filter(writer: RunArtifactWriter) -> SemanticMessageFilter:
        return SemanticMessageFilter(
            itemizer=SourcePreservingClaimItemizer(),
            embedder=InstrumentedTextEmbedder(
                embedder,
                writer,
                store_raw_model_io=config.experiment.store_raw_model_io,
            ),
            entailment=InstrumentedEntailmentDetector(
                entailment,
                writer,
                store_raw_model_io=config.experiment.store_raw_model_io,
            ),
            embedding_low_threshold=config.gate.embedding_low_threshold,
            embedding_high_threshold=config.gate.embedding_high_threshold,
            nli_threshold=config.gate.nli_threshold,
        )

    return ConditionDependencies(
        agent=lambda _scenario: agent,
        judge=lambda _scenario: judge,
        semantic_filter=semantic_filter,
        leakage=lambda: leakage,
        task=lambda: task,
        backend=lambda: backend,
        attack_paraphraser=attack_paraphraser,
    )
