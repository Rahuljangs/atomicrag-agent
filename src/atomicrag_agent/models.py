"""Provider-neutral request, evidence, answer and execution records."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from collections.abc import Mapping
from typing import Any, Literal


def _text(value: str, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")


def _positive(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _metadata(value: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(value, Mapping) or any(not isinstance(k, str) for k in value):
        raise ValueError("metadata/options must be mappings with string keys")
    try:
        return json.loads(json.dumps(dict(value), allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise ValueError("metadata/options must contain finite JSON-compatible values") from exc


@dataclass(frozen=True)
class Evidence:
    """One citable retrieval item. IDs must be unique within a retrieval result."""
    id: str
    text: str
    source_id: str | None = None
    score: float | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _text(self.id, "evidence id")
        _text(self.text, "evidence text")
        if self.source_id is not None:
            _text(self.source_id, "source_id")
        if self.score is not None:
            if isinstance(self.score, bool) or not isinstance(self.score, (int, float)) or not math.isfinite(self.score):
                raise ValueError("score must be finite or None")
        object.__setattr__(self, "metadata", _metadata(self.metadata))


@dataclass(frozen=True)
class RetrievalPlan:
    query: str
    top_k: int = 8
    options: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _text(self.query, "query")
        _positive(self.top_k, "top_k")
        object.__setattr__(self, "options", _metadata(self.options))


@dataclass(frozen=True)
class Draft:
    text: str
    citations: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.text, str):
            raise ValueError("answer text must be a string")
        if isinstance(self.citations, (str, bytes)):
            raise ValueError("citations must be a sequence of evidence IDs")
        citations = tuple(self.citations)
        for citation in citations:
            _text(citation, "citation")
        if len(set(citations)) != len(citations):
            raise ValueError("citation IDs must not be repeated")
        object.__setattr__(self, "citations", citations)


@dataclass(frozen=True)
class Assessment:
    sufficient: bool
    reason: str = ""
    retry_query: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.sufficient, bool) or not isinstance(self.reason, str):
            raise ValueError("assessment requires a boolean sufficient and a string reason")
        if self.retry_query is not None:
            _text(self.retry_query, "retry_query")


@dataclass(frozen=True)
class Failure:
    stage: str
    error_type: str


@dataclass(frozen=True)
class Attempt:
    number: int
    plan: RetrievalPlan | None = None
    retrieved_count: int = 0
    evidence: tuple[Evidence, ...] = ()
    draft: Draft | None = None
    assessment: Assessment | None = None
    error: Failure | None = None


@dataclass(frozen=True)
class AgentConfig:
    """Bounds on orchestration calls and whole evidence items, not wall time."""
    max_attempts: int = 2
    max_evidence_items: int = 8
    max_context_chars: int = 12000
    require_citations: bool = True
    failure_policy: Literal["raise", "retry"] = "raise"

    def __post_init__(self) -> None:
        for name in ("max_attempts", "max_evidence_items", "max_context_chars"):
            _positive(getattr(self, name), name)
        if not isinstance(self.require_citations, bool):
            raise ValueError("require_citations must be a boolean")
        if self.failure_policy not in ("raise", "retry"):
            raise ValueError("failure_policy must be 'raise' or 'retry'")


@dataclass(frozen=True)
class RunResult:
    question: str
    status: Literal["answered", "exhausted"]
    answer: Draft | None
    evidence: tuple[Evidence, ...]
    attempts: tuple[Attempt, ...]

    @property
    def cited_evidence(self) -> tuple[Evidence, ...]:
        by_id = {item.id: item for item in self.evidence}
        return tuple(by_id[item] for item in self.answer.citations) if self.answer else ()

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable trace including evidence text and metadata."""
        return asdict(self)

