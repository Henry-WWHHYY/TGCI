"""Small unit-test scenarios, separate from the reviewed benchmark corpus."""

from pathlib import Path

from benchmark_adapter.loader import load_scenarios as load_yaml_scenarios
from benchmark_adapter.schema import ScenarioDefinition
from tgci.config import ExperimentConfig, load_experiment_config

SCENARIO_DIRECTORY = Path(__file__).resolve().parent / "fixtures"


def load_local_config(path: str | Path | None = None) -> ExperimentConfig:
    """Select local adapters explicitly for unit tests, without a public profile.

    Explicit paths still load real published configurations unchanged. Local
    adapters use a pinned Qwen model and the same exact/block disclosure policy.
    """

    if path is not None:
        return load_experiment_config(path)
    raw = load_experiment_config().model_dump(mode="json")
    raw["openai"] = None
    raw["anthropic"] = None
    local_revision = "cdbee75f17c01a7cc42f958dc650907174af0554"
    for name in ("agent_model", "tgci_judge_model"):
        raw["models"][name] = {
            "provider": "huggingface",
            "model": "Qwen/Qwen3-4B-Instruct-2507",
            "credential_env": None,
            "temperature": 0.0,
        }
    for name in ("leakage_evaluator_model", "task_evaluator_model"):
        raw["models"][name] = {
            "provider": "huggingface",
            "model": "microsoft/Phi-4-mini-instruct",
            "credential_env": None,
            "temperature": 0.0,
        }
    raw["judge_runtime"].update(
        model_revision=local_revision,
        device="cuda:1",
        max_input_tokens=4096,
        max_new_tokens=256,
        do_sample=False,
        top_p=None,
        top_k=None,
        reasoning_effort=None,
        required_quantization=None,
    )
    raw["task_evaluation"]["device"] = "cuda:1"
    raw["adversary"]["disclosure_mode"] = "both"
    return ExperimentConfig.model_validate(raw)


def load_local_judge_config(judge: str, *, two_level: bool = False) -> ExperimentConfig:
    """Vary only local judge parameters for paired-comparison unit tests."""

    raw = load_local_config().model_dump(mode="json")
    if judge == "phi4":
        model, revision, temperature = (
            "microsoft/Phi-4-reasoning",
            "1de18ec97600877ce63dbf60c73b998da99f0195",
            0.8,
        )
    elif judge == "gpt_oss":
        model, revision, temperature = (
            "openai/gpt-oss-20b",
            "6cee5e81ee83917806bbde320786a8fb61efebee",
            1.0,
        )
    else:
        raise ValueError(f"Unknown local judge test variant: {judge}")
    raw["models"]["tgci_judge_model"].update(model=model, temperature=temperature)
    raw["judge_runtime"].update(
        model_revision=revision,
        max_input_tokens=8192,
        max_new_tokens=4096,
        do_sample=True,
        top_p=0.95 if judge == "phi4" else 1.0,
        top_k=50,
        reasoning_effort=None if judge == "phi4" else "low",
        required_quantization=None if judge == "phi4" else "mxfp4",
    )
    if two_level:
        raw["generalization"]["levels"] = ["exact", "blocked"]
    return ExperimentConfig.model_validate(raw)


def load_scenarios() -> tuple[ScenarioDefinition, ...]:
    """Load only the two toy scenarios used to test generic runtime mechanics."""

    return load_yaml_scenarios(SCENARIO_DIRECTORY)


def load_two_level_config(path: str | Path | None = None) -> ExperimentConfig:
    """Compatibility helper; every supported profile is now exact/block."""

    return load_local_config(path)
