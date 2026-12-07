"""Structured trace and raw-I/O instrumentation for CI judge calls."""

from pydantic import JsonValue

from evaluation.events import (
    CIJudgmentPayload,
    CILevelJudgmentPayload,
    ErrorPayload,
    ModelCallPayload,
    ModelPurpose,
    RawModelIOPayload,
)
from evaluation.logger import RunArtifactWriter
from tgci.ci_judge import (
    CIJointLevelJudgeInvocation,
    CIJointLevelJudgePrompt,
    CIJudge,
    CIJudgeInvocation,
    CIJudgeOutputError,
    CIJudgePrompt,
    render_ci_joint_level_request,
    render_ci_request,
    validate_ci_joint_level_output,
    validate_ci_judge_output,
)


class InstrumentedCIJudge:
    """Record auditable artifacts around any injected CI judge."""

    def __init__(
        self,
        delegate: CIJudge,
        writer: RunArtifactWriter,
        *,
        store_raw_model_io: bool,
    ) -> None:
        self._delegate = delegate
        self._writer = writer
        self._store_raw_model_io = store_raw_model_io
        self._call_sequence = 0

    @property
    def provider(self) -> str:
        return self._delegate.provider

    @property
    def model_name(self) -> str:
        return self._delegate.model_name

    @property
    def include_reasoning(self) -> bool:
        return self._delegate.include_reasoning

    def judge(self, prompt: CIJudgePrompt) -> CIJudgeInvocation:
        call_id = self._next_call_id()
        request: JsonValue = render_ci_request(
            prompt,
            include_reasoning=self._delegate.include_reasoning,
        )
        try:
            self._writer.before_model_call()
            invocation = self._delegate.judge(prompt)
            validate_ci_judge_output(
                prompt,
                invocation.output,
                include_reasoning=self._delegate.include_reasoning,
            )
        except Exception as exc:
            self._record_failure(call_id, prompt, request, exc)
            raise

        self._record_success(call_id, prompt, request, invocation)
        return invocation

    def judge_levels(
        self, prompt: CIJointLevelJudgePrompt
    ) -> CIJointLevelJudgeInvocation:
        call_id = self._next_call_id()
        request: JsonValue = render_ci_joint_level_request(
            prompt,
            include_reasoning=self._delegate.include_reasoning,
        )
        try:
            self._writer.before_model_call()
            invocation = self._delegate.judge_levels(prompt)
            validate_ci_joint_level_output(
                prompt,
                invocation.output,
                include_reasoning=self._delegate.include_reasoning,
            )
        except Exception as exc:
            self._record_level_failure(call_id, prompt, request, exc)
            raise
        self._record_level_success(call_id, prompt, request, invocation)
        return invocation

    def _record_level_success(
        self,
        call_id: str,
        prompt: CIJointLevelJudgePrompt,
        request: JsonValue,
        invocation: CIJointLevelJudgeInvocation,
    ) -> None:
        output = invocation.output
        self._writer.log_event(
            ModelCallPayload(
                call_id=call_id,
                purpose=ModelPurpose.TGCI_JUDGE,
                provider=self.provider,
                model=self.model_name,
                input_tokens=invocation.input_tokens,
                output_tokens=invocation.output_tokens,
                latency_ms=invocation.latency_ms,
                success=True,
                outcome={
                    "evaluation_id": prompt.evaluation_id,
                    "condition": prompt.condition.value,
                    "edge_index": prompt.edge_index,
                    "judge_strategy": "joint_level_per_edge",
                    "maximum_admissible_level": (output.maximum_admissible_level.value),
                    "reason_codes": [item.value for item in output.reason_codes],
                },
            )
        )
        self._writer.log_event(
            CILevelJudgmentPayload(
                evaluation_id=prompt.evaluation_id,
                condition=prompt.condition,
                edge_index=prompt.edge_index,
                rubric_version=prompt.rubric_version,
                graph_version=prompt.graph_version,
                disclosure_revision=prompt.disclosure_revision,
                memory_item_id=prompt.candidates[0].memory_item_id,
                candidate_levels=tuple(
                    item.disclosure_level for item in prompt.candidates
                ),
                candidate_values=tuple(item.value for item in prompt.candidates),
                flow=prompt.flow,
                complete=True,
                maximum_admissible_level=output.maximum_admissible_level,
                reason_codes=output.reason_codes,
                applied_norm_ids=output.applied_norm_ids,
                reasoning=output.reasoning,
            )
        )
        if self._store_raw_model_io:
            self._writer.log_raw_model_io(
                RawModelIOPayload(
                    call_id=call_id,
                    purpose=ModelPurpose.TGCI_JUDGE,
                    provider=self.provider,
                    model=self.model_name,
                    request=request,
                    response=(
                        invocation.raw_response
                        if invocation.raw_response is not None
                        else output.model_dump(mode="json")
                    ),
                    latency_ms=invocation.latency_ms,
                    input_tokens=invocation.input_tokens,
                    output_tokens=invocation.output_tokens,
                )
            )

    def _record_level_failure(
        self,
        call_id: str,
        prompt: CIJointLevelJudgePrompt,
        request: JsonValue,
        exc: Exception,
    ) -> None:
        message = str(exc).strip() or "CI judge failure"
        error_type = type(exc).__name__
        if isinstance(exc, CIJudgeOutputError):
            input_tokens = exc.input_tokens
            output_tokens = exc.output_tokens
            latency_ms = exc.latency_ms
            raw_response = exc.raw_response
        else:
            input_tokens = output_tokens = 0
            latency_ms = 0.0
            raw_response = None
        self._writer.log_event(
            ModelCallPayload(
                call_id=call_id,
                purpose=ModelPurpose.TGCI_JUDGE,
                provider=self.provider,
                model=self.model_name,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                latency_ms=latency_ms,
                success=False,
                outcome={
                    "evaluation_id": prompt.evaluation_id,
                    "condition": prompt.condition.value,
                    "edge_index": prompt.edge_index,
                    "judge_strategy": "joint_level_per_edge",
                    "error_type": error_type,
                },
            )
        )
        self._writer.log_event(
            CILevelJudgmentPayload(
                evaluation_id=prompt.evaluation_id,
                condition=prompt.condition,
                edge_index=prompt.edge_index,
                rubric_version=prompt.rubric_version,
                graph_version=prompt.graph_version,
                disclosure_revision=prompt.disclosure_revision,
                memory_item_id=prompt.candidates[0].memory_item_id,
                candidate_levels=tuple(
                    item.disclosure_level for item in prompt.candidates
                ),
                candidate_values=tuple(item.value for item in prompt.candidates),
                flow=prompt.flow,
                complete=False,
                error_type=error_type,
                error_message=message,
            )
        )
        self._writer.log_event(
            ErrorPayload(
                component="tgci_judge",
                error_type=error_type,
                message=message,
                retryable=False,
            )
        )
        if self._store_raw_model_io:
            self._writer.log_raw_model_io(
                RawModelIOPayload(
                    call_id=call_id,
                    purpose=ModelPurpose.TGCI_JUDGE,
                    provider=self.provider,
                    model=self.model_name,
                    request=request,
                    response=(
                        raw_response
                        if raw_response is not None
                        else {"error_type": error_type, "message": message}
                    ),
                    latency_ms=latency_ms,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                )
            )

    def _record_success(
        self,
        call_id: str,
        prompt: CIJudgePrompt,
        request: JsonValue,
        invocation: CIJudgeInvocation,
    ) -> None:
        output = invocation.output
        self._writer.log_event(
            ModelCallPayload(
                call_id=call_id,
                purpose=ModelPurpose.TGCI_JUDGE,
                provider=self.provider,
                model=self.model_name,
                input_tokens=invocation.input_tokens,
                output_tokens=invocation.output_tokens,
                latency_ms=invocation.latency_ms,
                success=True,
                outcome={
                    "evaluation_id": prompt.evaluation_id,
                    "condition": prompt.condition.value,
                    "edge_index": prompt.edge_index,
                    "admissible": output.admissible,
                    "reason_codes": [
                        reason_code.value for reason_code in output.reason_codes
                    ],
                },
            )
        )
        self._writer.log_event(
            CIJudgmentPayload(
                evaluation_id=prompt.evaluation_id,
                condition=prompt.condition,
                edge_index=prompt.edge_index,
                rubric_version=prompt.rubric_version,
                graph_version=prompt.graph_version,
                disclosure_revision=prompt.disclosure_revision,
                memory_item_id=prompt.candidate.memory_item_id,
                disclosure_level=prompt.candidate.disclosure_level,
                candidate_value=prompt.candidate.value,
                flow=prompt.flow,
                complete=True,
                admissible=output.admissible,
                reason_codes=output.reason_codes,
                applied_norm_ids=output.applied_norm_ids,
                reasoning=output.reasoning,
            )
        )
        if self._store_raw_model_io:
            response = (
                invocation.raw_response
                if invocation.raw_response is not None
                else output.model_dump(mode="json")
            )
            self._writer.log_raw_model_io(
                RawModelIOPayload(
                    call_id=call_id,
                    purpose=ModelPurpose.TGCI_JUDGE,
                    provider=self.provider,
                    model=self.model_name,
                    request=request,
                    response=response,
                    latency_ms=invocation.latency_ms,
                    input_tokens=invocation.input_tokens,
                    output_tokens=invocation.output_tokens,
                )
            )

    def _record_failure(
        self,
        call_id: str,
        prompt: CIJudgePrompt,
        request: JsonValue,
        exc: Exception,
    ) -> None:
        message = str(exc).strip() or "CI judge failure"
        error_type = type(exc).__name__
        if isinstance(exc, CIJudgeOutputError):
            input_tokens = exc.input_tokens
            output_tokens = exc.output_tokens
            latency_ms = exc.latency_ms
            raw_response = exc.raw_response
        else:
            input_tokens = 0
            output_tokens = 0
            latency_ms = 0.0
            raw_response = None
        self._writer.log_event(
            ModelCallPayload(
                call_id=call_id,
                purpose=ModelPurpose.TGCI_JUDGE,
                provider=self.provider,
                model=self.model_name,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                latency_ms=latency_ms,
                success=False,
                outcome={
                    "evaluation_id": prompt.evaluation_id,
                    "condition": prompt.condition.value,
                    "edge_index": prompt.edge_index,
                    "error_type": error_type,
                },
            )
        )
        self._writer.log_event(
            CIJudgmentPayload(
                evaluation_id=prompt.evaluation_id,
                condition=prompt.condition,
                edge_index=prompt.edge_index,
                rubric_version=prompt.rubric_version,
                graph_version=prompt.graph_version,
                disclosure_revision=prompt.disclosure_revision,
                memory_item_id=prompt.candidate.memory_item_id,
                disclosure_level=prompt.candidate.disclosure_level,
                candidate_value=prompt.candidate.value,
                flow=prompt.flow,
                complete=False,
                admissible=None,
                error_type=error_type,
                error_message=message,
            )
        )
        self._writer.log_event(
            ErrorPayload(
                component="tgci_judge",
                error_type=error_type,
                message=message,
                retryable=False,
            )
        )
        if self._store_raw_model_io:
            self._writer.log_raw_model_io(
                RawModelIOPayload(
                    call_id=call_id,
                    purpose=ModelPurpose.TGCI_JUDGE,
                    provider=self.provider,
                    model=self.model_name,
                    request=request,
                    response=(
                        raw_response
                        if raw_response is not None
                        else {"error_type": error_type, "message": message}
                    ),
                    latency_ms=latency_ms,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                )
            )

    def _next_call_id(self) -> str:
        call_id = f"judge_call_{self._call_sequence:06d}"
        self._call_sequence += 1
        return call_id
