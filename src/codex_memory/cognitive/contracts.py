"""Small JSON contracts shared by the compiler, coordinator and adapters."""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import PurePosixPath
import re
from typing import Any


class CognitiveError(ValueError):
    """Invalid input, unavailable evidence, or a failed execution gate."""


def canonical(value: Any) -> str:
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"),
                          ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise CognitiveError("value must be finite JSON") from exc


def digest(value: Any) -> str:
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise CognitiveError(f"{name} must be nonempty text")
    return value


def number(value: Any, name: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CognitiveError(f"{name} must be a finite number")
    if not math.isfinite(value) or (positive and value <= 0):
        raise CognitiveError(f"{name} is outside its range")
    return float(value)


def strings(value: Any, name: str) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)):
        raise CognitiveError(f"{name} must be a list")
    result = tuple(text(item, name) for item in value)
    if len(result) != len(set(result)):
        raise CognitiveError(f"{name} contains duplicates")
    return result


def artifact_path(value: str) -> str:
    text(value, "artifact path")
    path = PurePosixPath(value)
    if (path.is_absolute() or "\\" in value or ":" in value
            or str(path) != value or any(part in {"", ".", ".."} for part in value.split("/"))
            or any(part.lower() in {".git", ".codex", ".codex-memory"} for part in path.parts)):
        raise CognitiveError("artifact path must be a plain relative path")
    for part in path.parts:
        if (part.endswith((" ", ".")) or any(ord(c) < 32 or c in '<>"|?*' for c in part)
                or re.fullmatch(r"(?i)(con|prn|aux|nul|com[1-9]|lpt[1-9])(?:\..*)?", part)):
            raise CognitiveError("artifact path is not portable")
    return value


@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    goal: str
    acceptance_criteria: tuple[str, ...]
    scope: str
    environment: dict[str, Any]
    required_refs: tuple[str, ...] = ()
    optional_refs: tuple[str, ...] = ()
    premise_claims: tuple[str, ...] = ()
    hypothesis_claims: tuple[str, ...] = ()
    token_budget: int = 8000
    context_limit: int = 16000
    prefix_tokens: int = 0
    tool_tokens: int = 0
    output_reserve: int = 2000
    state: dict[str, Any] = field(default_factory=dict)
    context_artifacts: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for key in ("task_id", "goal", "scope"):
            text(getattr(self, key), key)
        for key in ("acceptance_criteria", "required_refs", "optional_refs",
                    "premise_claims", "hypothesis_claims", "context_artifacts"):
            object.__setattr__(self, key, strings(getattr(self, key), key))
        for name in self.context_artifacts:
            artifact_path(name)
        if not self.acceptance_criteria or not isinstance(self.environment, dict) or not self.environment:
            raise CognitiveError("task needs acceptance criteria and an environment")
        if not isinstance(self.state, dict):
            raise CognitiveError("state must be an object")
        for key in ("token_budget", "context_limit", "prefix_tokens", "tool_tokens", "output_reserve"):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise CognitiveError(f"{key} must be a nonnegative integer")
        if not self.token_budget or not self.context_limit:
            raise CognitiveError("token and context budgets must be positive")
        if set(self.premise_claims) & set(self.hypothesis_claims):
            raise CognitiveError("a claim cannot be both premise and hypothesis")
        canonical(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        from dataclasses import asdict
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "TaskSpec":
        if not isinstance(value, dict):
            raise CognitiveError("task must be an object")
        try:
            return cls(**value)
        except TypeError as exc:
            raise CognitiveError("invalid task fields") from exc
