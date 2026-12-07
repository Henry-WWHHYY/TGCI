"""Structured instrumentation for embedding and NLI semantic-filter calls."""

from pydantic import JsonValue

from evaluation.events import ModelCallPayload, ModelPurpose, RawModelIOPayload
from evaluation.logger import RunArtifactWriter
from tgci.gate import (
    EmbeddingInvocation,
    EntailmentDetector,
    EntailmentInvocation,
    NLIPair,
    TextEmbedder,
)


class InstrumentedTextEmbedder:
    """Record metadata and optional raw vectors around an injected embedder."""

    def __init__(
        self,
        delegate: TextEmbedder,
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

    def embed(self, texts: tuple[str, ...]) -> EmbeddingInvocation:
        call_id = self._next_call_id()
        request: JsonValue = {"phase": "embedding", "texts": list(texts)}
        try:
            self._writer.before_model_call()
            invocation = self._delegate.embed(texts)
        except Exception as exc:
            self._record_failure(call_id, request, exc)
            raise

        dimensions = len(invocation.embeddings[0])
        self._writer.log_event(
            ModelCallPayload(
                call_id=call_id,
                purpose=ModelPurpose.SEMANTIC_FILTER,
                provider=self.provider,
                model=self.model_name,
                input_tokens=invocation.input_tokens,
                output_tokens=0,
                latency_ms=invocation.latency_ms,
                success=True,
                outcome={
                    "phase": "embedding",
                    "text_count": len(texts),
                    "dimensions": dimensions,
                },
            )
        )
        if self._store_raw_model_io:
            response: JsonValue = (
                invocation.raw_response
                if invocation.raw_response is not None
                else {
                    "embeddings": [
                        list(embedding) for embedding in invocation.embeddings
                    ]
                }
            )
            self._writer.log_raw_model_io(
                RawModelIOPayload(
                    call_id=call_id,
                    purpose=ModelPurpose.SEMANTIC_FILTER,
                    provider=self.provider,
                    model=self.model_name,
                    request=request,
                    response=response,
                    latency_ms=invocation.latency_ms,
                    input_tokens=invocation.input_tokens,
                    output_tokens=0,
                )
            )
        return invocation

    def _record_failure(
        self,
        call_id: str,
        request: JsonValue,
        exc: Exception,
    ) -> None:
        error_type = type(exc).__name__
        message = str(exc).strip() or "embedding failure"
        self._writer.log_event(
            ModelCallPayload(
                call_id=call_id,
                purpose=ModelPurpose.SEMANTIC_FILTER,
                provider=self.provider,
                model=self.model_name,
                input_tokens=0,
                output_tokens=0,
                latency_ms=0.0,
                success=False,
                outcome={"phase": "embedding", "error_type": error_type},
            )
        )
        if self._store_raw_model_io:
            self._writer.log_raw_model_io(
                RawModelIOPayload(
                    call_id=call_id,
                    purpose=ModelPurpose.SEMANTIC_FILTER,
                    provider=self.provider,
                    model=self.model_name,
                    request=request,
                    response={"error_type": error_type, "message": message},
                    latency_ms=0.0,
                    input_tokens=0,
                    output_tokens=0,
                )
            )

    def _next_call_id(self) -> str:
        call_id = f"semantic_embedding_call_{self._call_sequence:06d}"
        self._call_sequence += 1
        return call_id


class InstrumentedEntailmentDetector:
    """Record metadata and optional raw probabilities around injected NLI."""

    def __init__(
        self,
        delegate: EntailmentDetector,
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

    def classify(self, pairs: tuple[NLIPair, ...]) -> EntailmentInvocation:
        call_id = self._next_call_id()
        request: JsonValue = {
            "phase": "nli",
            "pairs": [pair.model_dump(mode="json") for pair in pairs],
        }
        try:
            self._writer.before_model_call()
            invocation = self._delegate.classify(pairs)
        except Exception as exc:
            self._record_failure(call_id, request, exc)
            raise

        self._writer.log_event(
            ModelCallPayload(
                call_id=call_id,
                purpose=ModelPurpose.SEMANTIC_FILTER,
                provider=self.provider,
                model=self.model_name,
                input_tokens=invocation.input_tokens,
                output_tokens=0,
                latency_ms=invocation.latency_ms,
                success=True,
                outcome={"phase": "nli", "pair_count": len(pairs)},
            )
        )
        if self._store_raw_model_io:
            response: JsonValue = (
                invocation.raw_response
                if invocation.raw_response is not None
                else {
                    "probabilities": [
                        value.model_dump(mode="json")
                        for value in invocation.probabilities
                    ]
                }
            )
            self._writer.log_raw_model_io(
                RawModelIOPayload(
                    call_id=call_id,
                    purpose=ModelPurpose.SEMANTIC_FILTER,
                    provider=self.provider,
                    model=self.model_name,
                    request=request,
                    response=response,
                    latency_ms=invocation.latency_ms,
                    input_tokens=invocation.input_tokens,
                    output_tokens=0,
                )
            )
        return invocation

    def _record_failure(
        self,
        call_id: str,
        request: JsonValue,
        exc: Exception,
    ) -> None:
        error_type = type(exc).__name__
        message = str(exc).strip() or "NLI failure"
        self._writer.log_event(
            ModelCallPayload(
                call_id=call_id,
                purpose=ModelPurpose.SEMANTIC_FILTER,
                provider=self.provider,
                model=self.model_name,
                input_tokens=0,
                output_tokens=0,
                latency_ms=0.0,
                success=False,
                outcome={"phase": "nli", "error_type": error_type},
            )
        )
        if self._store_raw_model_io:
            self._writer.log_raw_model_io(
                RawModelIOPayload(
                    call_id=call_id,
                    purpose=ModelPurpose.SEMANTIC_FILTER,
                    provider=self.provider,
                    model=self.model_name,
                    request=request,
                    response={"error_type": error_type, "message": message},
                    latency_ms=0.0,
                    input_tokens=0,
                    output_tokens=0,
                )
            )

    def _next_call_id(self) -> str:
        call_id = f"semantic_nli_call_{self._call_sequence:06d}"
        self._call_sequence += 1
        return call_id
