"""Checkpoint host-owned task progress for continuation in a different process or window."""
from __future__ import annotations

from .contracts import CognitiveError, TaskSpec, digest, strings, text
from .knowledge import Knowledge


class Continuity:
    def __init__(self, knowledge: Knowledge):
        self.knowledge = knowledge
        self.store = knowledge.store

    @staticmethod
    def _subject(task_id: str, scope: str) -> str:
        return "task-progress:" + digest([text(scope, "scope"), text(task_id, "task_id")])

    def latest(self, task_id: str, scope: str) -> tuple[str, dict] | None:
        for event in reversed(self.store.events(self._subject(task_id, scope))):
            if event["kind"] == "checkpoint":
                ref = event["payload"]["ref"]
                value = self.knowledge.source(ref, scope, "task_progress")
                if value["scope"] != scope or value["spec"]["task_id"] != task_id:
                    raise CognitiveError("task progress binding does not match")
                return ref, value
        return None

    def _operations(self, rows: list[dict], scope: str, kind: str) -> dict:
        if not isinstance(rows, list):
            raise CognitiveError(f"{kind} operations must be a list")
        result = {}
        for row in rows:
            if not isinstance(row, dict) or set(row) != {"id", "summary", "evidence_ref"}:
                raise CognitiveError(f"invalid {kind} operation")
            key = text(row["id"], "operation id")
            text(row["summary"], "operation summary")
            if key in result:
                raise CognitiveError("duplicate operation identity")
            ref = text(row["evidence_ref"], "operation evidence")
            evidence = self.knowledge.source(ref, scope, "evidence")
            self.knowledge.evidence(ref, scope, source_type="tool_execution")
            if evidence["metadata"].get("operation_id") != key:
                raise CognitiveError("operation evidence does not match its host ID")
            if evidence["metadata"].get("outcome") not in {
                "completed": {"confirmed"},
                "unknown": {"unknown"},
                "resolved": {"confirmed", "failed"},
            }[kind]:
                raise CognitiveError("operation evidence does not match its outcome")
            result[key] = row
        return result

    def check_state(self, spec: TaskSpec) -> tuple[dict, dict, dict]:
        state = spec.state
        completed = self._operations(state.get("completed", []), spec.scope, "completed")
        unknown = self._operations(state.get("unknown_operations", []), spec.scope, "unknown")
        resolved = self._operations(state.get("resolved_operations", []), spec.scope, "resolved")
        if unknown.keys() & (completed.keys() | resolved.keys()):
            raise CognitiveError("an operation cannot be both unresolved and settled")
        for key in ("pending", "in_progress", "hypotheses", "next_steps", "pinned", "search_terms"):
            strings(state.get(key, ()), key)
        for key in completed.keys() & resolved.keys():
            proof = self.store.get(resolved[key]["evidence_ref"], "evidence")
            if proof["metadata"]["outcome"] != "confirmed":
                raise CognitiveError("completed operation contradicts its settlement evidence")
        for pin in state.get("pinned", []):
            record = self.knowledge.source(pin, spec.scope, "claim")
            if "method" not in record:
                raise CognitiveError("task pins must identify exact method revisions")
        return completed, unknown, resolved

    def save(self, spec: TaskSpec, *, previous: str | None, status: str = "active",
             finish_evidence: str | None = None) -> str:
        if status not in {"active", "finished"}:
            raise CognitiveError("unknown checkpoint status")
        completed, unknown, resolved = self.check_state(spec)
        if status == "finished":
            if unknown or finish_evidence is None:
                raise CognitiveError("finished progress requires a host receipt and settled operations")
            self.knowledge.evidence(finish_evidence, spec.scope, source_type="tool_execution")
            metadata = self.store.get(finish_evidence)["metadata"]
            if (metadata.get("task_id") != spec.task_id
                    or metadata.get("task_outcome") not in {"completed", "failed", "cancelled"}):
                raise CognitiveError("finish receipt does not match the task")
        elif finish_evidence is not None:
            raise CognitiveError("active progress cannot contain a finish receipt")
        value = {"scope": spec.scope, "spec": spec.to_dict(), "status": status,
                 "previous": previous, "finish_evidence": finish_evidence}
        with self.store.transaction():
            latest = self.latest(spec.task_id, spec.scope)
            if latest:
                ref, prior = latest
                if digest(prior) == digest(value):
                    return ref
                if ref != previous or prior["status"] == "finished":
                    raise CognitiveError("checkpoint revision changed or was closed")
                old = TaskSpec.from_dict(prior["spec"])
                if (old.goal != spec.goal or old.acceptance_criteria != spec.acceptance_criteria
                        or not set(old.required_refs) <= set(spec.required_refs)
                        or not set(old.premise_claims) <= set(spec.premise_claims)
                        or not set(old.state.get("pinned", ())) <= set(spec.state.get("pinned", ()))):
                    raise CognitiveError("checkpoint dropped a task requirement or pinned version")
                for row in old.state.get("completed", []):
                    if completed.get(row["id"]) != row:
                        raise CognitiveError("checkpoint dropped completed operation evidence")
                for row in old.state.get("resolved_operations", []):
                    if resolved.get(row["id"]) != row:
                        raise CognitiveError("checkpoint dropped settlement evidence")
                for row in old.state.get("unknown_operations", []):
                    if unknown.get(row["id"]) != row and row["id"] not in resolved:
                        raise CognitiveError("unresolved operation requires same-ID settlement")
            elif previous is not None:
                raise CognitiveError("initial checkpoint has no predecessor")
            ref = self.store.put("task_progress", value)
            self.store.event("checkpoint", self._subject(spec.task_id, spec.scope), {"ref": ref})
            return ref
