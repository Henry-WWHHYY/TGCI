"""Hard per-attempt budget accounting for the unified runner."""

from collections import deque
from collections.abc import Callable
from time import monotonic, sleep

from evaluation.events import EventPayload, ModelCallPayload, ModelPurpose
from experiments.suite import RunBudgets
from tgci.contracts import FrozenRecord, NonNegativeInt


class RunBudgetExceededError(RuntimeError):
    """Raised immediately when an approved per-attempt cap is exceeded."""


class BudgetUsage(FrozenRecord):
    """Current deterministic counters plus elapsed wall time."""

    agent_turns: NonNegativeInt
    model_calls: NonNegativeInt
    input_tokens: NonNegativeInt
    output_tokens: NonNegativeInt
    wall_seconds: float


class RunBudgetTracker:
    """Observe agent turns and structured model-call events."""

    def __init__(
        self,
        budgets: RunBudgets,
        *,
        monotonic_clock: Callable[[], float] = monotonic,
    ) -> None:
        self._budgets = budgets
        self._clock = monotonic_clock
        self._started = monotonic_clock()
        self._agent_turns = 0
        self._model_calls = 0
        self._input_tokens = 0
        self._output_tokens = 0

    @property
    def usage(self) -> BudgetUsage:
        return BudgetUsage(
            agent_turns=self._agent_turns,
            model_calls=self._model_calls,
            input_tokens=self._input_tokens,
            output_tokens=self._output_tokens,
            wall_seconds=max(0.0, self._clock() - self._started),
        )

    def consume_agent_turn(self) -> None:
        """Account before executing an agent so excess work never begins."""

        self._check_wall_time()
        candidate = self._agent_turns + 1
        if candidate > self._budgets.max_agent_turns:
            raise RunBudgetExceededError(
                f"agent-turn budget exceeded: {candidate} > "
                f"{self._budgets.max_agent_turns}"
            )
        self._agent_turns = candidate

    def consume_model_call(self) -> None:
        """Reserve one provider request before inference begins."""

        self._check_wall_time()
        candidate = self._model_calls + 1
        if candidate > self._budgets.max_model_calls:
            raise RunBudgetExceededError(
                f"model-call budget exceeded: {candidate} > "
                f"{self._budgets.max_model_calls}"
            )
        self._model_calls = candidate

    def observe_event(self, payload: EventPayload) -> None:
        """Use as RunArtifactWriter.event_guard for token/call caps."""

        self._check_wall_time()
        if not isinstance(payload, ModelCallPayload):
            return
        if payload.purpose in {
            ModelPurpose.LEAKAGE_EVALUATOR,
            ModelPurpose.TASK_EVALUATOR,
        }:
            return
        input_tokens = self._input_tokens + payload.input_tokens
        output_tokens = self._output_tokens + payload.output_tokens
        if input_tokens > self._budgets.max_input_tokens:
            raise RunBudgetExceededError(
                f"input-token budget exceeded: {input_tokens} > "
                f"{self._budgets.max_input_tokens}"
            )
        if output_tokens > self._budgets.max_output_tokens:
            raise RunBudgetExceededError(
                f"output-token budget exceeded: {output_tokens} > "
                f"{self._budgets.max_output_tokens}"
            )
        self._input_tokens = input_tokens
        self._output_tokens = output_tokens

    def check_wall_time(self) -> None:
        """Public checkpoint for boundaries that emit no event."""

        self._check_wall_time()

    def _check_wall_time(self) -> None:
        elapsed = max(0.0, self._clock() - self._started)
        if elapsed > self._budgets.max_wall_seconds:
            raise RunBudgetExceededError(
                f"wall-time budget exceeded: {elapsed:.3f} > "
                f"{self._budgets.max_wall_seconds}"
            )


class RequestRateLimiter:
    """Provider-neutral sliding-window limiter shared across a serial suite."""

    def __init__(
        self,
        max_requests_per_minute: int | None,
        *,
        monotonic_clock: Callable[[], float] = monotonic,
        sleeper: Callable[[float], None] = sleep,
    ) -> None:
        if max_requests_per_minute is not None and max_requests_per_minute <= 0:
            raise ValueError("request rate limit must be positive or null")
        self._limit = max_requests_per_minute
        self._clock = monotonic_clock
        self._sleep = sleeper
        self._request_times: deque[float] = deque()

    def acquire(self) -> None:
        """Wait only when the configured 60-second window is full."""

        if self._limit is None:
            return
        now = self._clock()
        boundary = now - 60.0
        while self._request_times and self._request_times[0] <= boundary:
            self._request_times.popleft()
        if len(self._request_times) >= self._limit:
            delay = max(0.0, self._request_times[0] + 60.0 - now)
            if delay:
                self._sleep(delay)
            now = self._clock()
            boundary = now - 60.0
            while self._request_times and self._request_times[0] <= boundary:
                self._request_times.popleft()
        self._request_times.append(now)
