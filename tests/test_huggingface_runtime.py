"""Tests for shared deterministic local text-runtime helpers."""

import os
from pathlib import Path

import pytest

from tgci.huggingface_runtime import (
    _configure_cached_mxfp4_kernel,
    _lm_format_enforcer_transformers_builders,
)
from tgci.structured_output import constraint_compatible_schema


def test_decoder_schema_normalization_preserves_strict_validation_schema() -> None:
    schema = {
        "type": "object",
        "properties": {
            "identifier": {
                "type": "string",
                "pattern": "^[a-z]+$",
                "minLength": 1,
                "maxLength": 20,
            }
        },
    }

    decoder_schema = constraint_compatible_schema(schema)

    assert decoder_schema["properties"]["identifier"] == {
        "type": "string",
        "pattern": "^[a-z]+$",
    }
    assert schema["properties"]["identifier"]["minLength"] == 1
    assert schema["properties"]["identifier"]["maxLength"] == 20


def test_offline_mxfp4_uses_single_cached_kernel_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    snapshot = (
        tmp_path
        / "kernels--kernels-community--gpt-oss-triton-kernels"
        / "snapshots"
        / ("a" * 40)
    )
    (snapshot / "build" / "torch-cuda").mkdir(parents=True)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.delenv("LOCAL_KERNELS", raising=False)

    _configure_cached_mxfp4_kernel(tmp_path, local_files_only=True)

    assert os.environ["LOCAL_KERNELS"] == (
        "kernels-community/gpt-oss-triton-kernels=" + str(snapshot.resolve())
    )


def test_offline_mxfp4_prefers_cached_v1_ref(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repository = tmp_path / "kernels--kernels-community--gpt-oss-triton-kernels"
    snapshots = repository / "snapshots"
    first = snapshots / ("a" * 40)
    second = snapshots / ("b" * 40)
    (first / "build" / "torch-cuda").mkdir(parents=True)
    (second / "build" / "torch-cuda").mkdir(parents=True)
    (repository / "refs").mkdir()
    (repository / "refs" / "v1").write_text(second.name, encoding="utf-8")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.delenv("LOCAL_KERNELS", raising=False)

    _configure_cached_mxfp4_kernel(tmp_path, local_files_only=True)

    assert os.environ["LOCAL_KERNELS"].endswith(str(second.resolve()))


def test_offline_mxfp4_rejects_ambiguous_cached_snapshots(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    snapshots = (
        tmp_path / "kernels--kernels-community--gpt-oss-triton-kernels" / "snapshots"
    )
    for commit in ("a" * 40, "b" * 40):
        (snapshots / commit / "build" / "torch-cuda").mkdir(parents=True)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.delenv("LOCAL_KERNELS", raising=False)

    with pytest.raises(RuntimeError, match="ambiguous cached revisions"):
        _configure_cached_mxfp4_kernel(tmp_path, local_files_only=True)


def test_lm_format_enforcer_adapter_supports_transformers_five(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import transformers
    import transformers.tokenization_utils as tokenization_utils

    assert hasattr(transformers, "PreTrainedTokenizerBase")
    monkeypatch.delattr(tokenization_utils, "PreTrainedTokenizerBase", raising=False)

    build_tokenizer_data, build_prefix_function = (
        _lm_format_enforcer_transformers_builders()
    )

    assert callable(build_tokenizer_data)
    assert callable(build_prefix_function)
    assert (
        tokenization_utils.PreTrainedTokenizerBase
        is transformers.PreTrainedTokenizerBase
    )
