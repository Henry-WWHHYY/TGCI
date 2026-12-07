"""Provider-aware construction for independent outcome evaluators."""

from tgci.config import ExperimentConfig
from tgci.huggingface_outcome import (
    HuggingFaceLeakageEvaluator,
    HuggingFaceTaskEvaluator,
)
from tgci.leakage_evaluator import LeakageEvaluator
from tgci.openai_outcome import (
    APILeakageEvaluator,
    APITaskEvaluator,
    OpenAILeakageEvaluator,
    OpenAITaskEvaluator,
)
from tgci.structured_api import api_settings_for_role
from tgci.task_evaluator import TaskEvaluator


def build_leakage_evaluator(config: ExperimentConfig) -> LeakageEvaluator:
    """Build the configured local or native API leakage evaluator."""

    role = config.models.leakage_evaluator_model
    if role.provider == "huggingface":
        return HuggingFaceLeakageEvaluator.from_config(
            role,
            config.leakage_evaluation,
        )
    if role.provider in {"openai", "anthropic"}:
        adapter = (
            OpenAILeakageEvaluator if role.provider == "openai" else APILeakageEvaluator
        )
        return adapter.from_config(
            role,
            api_settings_for_role(config, "leakage_evaluator"),
            include_reasoning=config.leakage_evaluation.include_reasoning,
        )
    raise RuntimeError(f"unsupported leakage evaluator provider: {role.provider}")


def build_task_evaluator(config: ExperimentConfig) -> TaskEvaluator:
    """Build the configured local or native API task evaluator."""

    role = config.models.task_evaluator_model
    if role.provider == "huggingface":
        return HuggingFaceTaskEvaluator.from_config(
            role,
            config.task_evaluation,
        )
    if role.provider in {"openai", "anthropic"}:
        adapter = OpenAITaskEvaluator if role.provider == "openai" else APITaskEvaluator
        return adapter.from_config(
            role,
            api_settings_for_role(config, "task_evaluator"),
            include_reasoning=config.task_evaluation.include_reasoning,
        )
    raise RuntimeError(f"unsupported task evaluator provider: {role.provider}")
