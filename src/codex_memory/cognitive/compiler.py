"""Compile required context independently of optional retrieval and ranking."""
from __future__ import annotations

from contextlib import closing
from dataclasses import asdict, replace
import sqlite3
from typing import Any

from codex_memory.blob_store import BlobIntegrityError, BlobRef
from codex_memory.paths import RuntimePathError

from .contracts import CognitiveError, TaskSpec, canonical, digest, strings, text
from .continuity import Continuity
from .knowledge import AccessDenied, Authorize, Knowledge, matching_terms
from .references import Audience, References
from .store import CognitiveStore

_UNAVAILABLE = (CognitiveError, OSError, BlobIntegrityError, RuntimePathError, UnicodeError, sqlite3.Error)


class Compiler:
    def __init__(self, store: CognitiveStore, *, authorize: Authorize | None = None):
        self.store = store
        self.knowledge = Knowledge(store, authorize=authorize)
        self.continuity = Continuity(self.knowledge)
        self.references = References(self.knowledge)

    def _legacy(self, scope: str, query: str) -> dict[str, list[dict[str, Any]]]:
        """Preserve legacy project identity, authority and quoted memory references."""
        path = self.store.paths.db_path
        if not path.exists():
            return {"mandatory": [], "optional": []}
        from codex_memory.structured_ledger import connect_readonly_database
        from codex_memory.memory_authority import select_authorized_items
        from codex_memory.memory_scope import ScopeContext
        from codex_memory.project_memory_config import load_project_memory_config
        configuration = load_project_memory_config(self.store.paths.repo_root)
        with closing(connect_readonly_database(path)) as connection:
            items, _ = select_authorized_items(connection, self.store.blobs, session_id="",
                scope_context=ScopeContext(configuration.project_key_for(self.store.paths.repo_root),
                                           configuration.workspace_scope_keys), query=query)
        mandatory, optional = [], []
        for item in items:
            allows = self.knowledge.authorize
            if allows is not None and allows(item.identifier, scope) is not True:
                if item.certified:
                    raise AccessDenied("a required legacy constraint is unavailable")
                continue
            if item.certified:
                mandatory.append({"legacy_id": item.identifier, "statement": item.statement,
                    "evidence_refs": list(item.evidence), "source": "certified_constitution"})
            elif len(optional) < 32:
                optional.append({"legacy_id": item.identifier, "quoted_memory": item.line(),
                                 "role": "reference_only", "evidence_refs": list(item.evidence)})
        return {"mandatory": mandatory, "optional": optional}

    def _source(self, ref: str, spec: TaskSpec, audience: Audience | None, *, full: bool = False) -> dict:
        kind = self.store.kind(ref)
        value = self.knowledge.source(ref, spec.scope, kind)
        role = "reference_only"
        if kind == "claim":
            assessment = self.knowledge.assess(ref, spec.environment, spec.scope)
            if ref in spec.hypothesis_claims:
                role = "hypothesis"
            elif assessment["use_status"] == "allow_direct":
                role = "verified_reference"
            info = {"statement": value["statement"], "assessment": assessment,
                    "evidence_refs": value.get("evidence_refs", []), "dependencies": value["dependencies"]}
            if "method" in value:
                info["content"] = self.references.describe(ref, spec.scope)
                info["visibility"] = self.references.visibility(info["content"], spec.scope, audience)
            value = info
        elif kind == "evidence":
            value = self.references.describe(ref, spec.scope)
            value["visibility"] = self.references.visibility(value, spec.scope, audience)
            if full and value["visibility"] != "full_confirmed":
                value["text"] = self.knowledge.evidence(ref, spec.scope).decode("utf-8")
        elif kind == "constraint":
            self.knowledge.evidence(value["evidence_ref"], spec.scope, source_type="user_instruction")
        elif kind in {"failure", "verification"}:
            for proof in value["evidence_refs"]:
                self.knowledge.evidence(proof, spec.scope)
            if kind == "failure":
                for check in value.get("verification_refs", []):
                    verification = self.knowledge.source(check, spec.scope, "verification")
                    for proof in verification["evidence_refs"]:
                        self.knowledge.evidence(proof, spec.scope)
                value = {key: item for key, item in value.items() if key not in {"environment", "scope"}}
            else:
                value = {key: value[key] for key in ("subject_ref", "result", "evidence_refs", "method")}
        else:
            raise CognitiveError("unsupported context reference")
        return {"kind": kind, "value": value, "role": role}

    def _inputs(self, spec: TaskSpec, audience: Audience | None) -> tuple[dict, list[dict]]:
        gaps = []
        active_constraints, legacy = [], {"mandatory": [], "optional": []}
        try:
            active_constraints = self.knowledge.constraints(spec.scope)
        except _UNAVAILABLE:
            gaps.append({"reason": "UNREADABLE_SOURCE", "field": "constraints"})
        try:
            legacy = self._legacy(spec.scope, spec.goal)
        except _UNAVAILABLE:
            gaps.append({"reason": "UNREADABLE_SOURCE", "field": "legacy_constraints"})
        active = {ref for ref, _ in active_constraints}
        try:
            self.continuity.check_state(spec)
        except _UNAVAILABLE:
            gaps.append({"reason": "UNREADABLE_SOURCE", "field": "current_state"})

        required = set(spec.required_refs) | set(spec.premise_claims) | set(spec.hypothesis_claims) | active
        pins = spec.state.get("pinned", ())
        try:
            pins = set(strings(pins, "pinned"))
        except CognitiveError:
            pins = set()
        hard = set(spec.required_refs) | set(spec.premise_claims)
        hypotheses = set(spec.hypothesis_claims)
        hard -= hypotheses
        typed_claims = set(spec.premise_claims) | hypotheses | pins
        required.update(pins)
        pending = sorted(required)
        sources = {}
        while pending:
            ref = pending.pop()
            try:
                item = self._source(ref, spec, audience, full=True)
                if ref in active:
                    item["role"] = "user_constraint"
                if ref in typed_claims and item["kind"] != "claim":
                    raise CognitiveError("premises, hypotheses and pins must reference claims")
                if item["kind"] == "claim":
                    for dep in item["value"]["dependencies"]:
                        if dep not in required:
                            required.add(dep)
                            pending.append(dep)
                sources[ref] = item
            except AccessDenied:
                gaps.append({"reason": "ACCESS_DENIED", "ref": ref})
            except CognitiveError:
                gaps.append({"reason": "MISSING_REQUIRED", "ref": ref})
            except _UNAVAILABLE:
                gaps.append({"reason": "UNREADABLE_SOURCE", "ref": ref})
        # Only execution premises propagate revalidation to their dependencies.
        pending = list(hard)
        while pending:
            ref = pending.pop()
            item = sources.get(ref)
            if not item or item["kind"] != "claim":
                continue
            if item["role"] != "verified_reference":
                gaps.append({"reason": "REVALIDATION_REQUIRED", "ref": ref})
            for dep in item["value"]["dependencies"]:
                if dep not in hard:
                    hard.add(dep)
                    pending.append(dep)

        head = self.store.head()
        artifacts = {}
        for name in spec.context_artifacts:
            try:
                self.knowledge.source(head, spec.scope, "manifest")
                blob = self.store.files(head).get(name)
                if blob is None:
                    gaps.append({"reason": "MISSING_REQUIRED_ARTIFACT", "path": name})
                    continue
                data = self.store.blobs.read(BlobRef(**blob))
                artifacts[name] = {"text": data.decode("utf-8"), "sha256": blob["sha256"],
                                   "byte_size": blob["byte_size"]}
            except _UNAVAILABLE:
                gaps.append({"reason": "UNREADABLE_SOURCE", "path": name})
        return {"required": sorted(required), "sources": sources, "constraints": sorted(active),
                "legacy": legacy, "head": head, "artifacts": artifacts}, gaps

    def _candidates(self, spec: TaskSpec) -> list[str]:
        signals = strings(spec.state.get("search_terms", ()), "search_terms")
        query = " ".join((spec.goal, *signals))
        methods = []
        for ref, claim in self.store.objects("claim"):
            if "method" not in claim:
                continue
            matches = matching_terms(claim["method"]["terms"], query)
            if matches:
                methods.append((-len(matches), ref))
        failures = self.knowledge.failures(spec.scope, query, environment=spec.environment)
        return list(dict.fromkeys([*spec.optional_refs, *(ref for _, ref in sorted(methods)),
                                   *(ref for ref, _ in failures[:4])]))

    def compile(self, spec: TaskSpec, attempt_id: str, generation: int,
                *, audience: Audience | None = None) -> dict[str, Any]:
        text(attempt_id, "attempt_id")
        if type(generation) is not int or generation < 0:
            raise CognitiveError("invalid execution generation")
        if audience is not None and (audience.task_id != spec.task_id
                or audience.window_id != attempt_id or audience.generation != generation):
            raise CognitiveError("audience does not match the task window")
        with self.store.transaction():
            return self._compile(spec, attempt_id, generation, audience)

    def _compile(self, spec: TaskSpec, attempt_id: str, generation: int, audience: Audience | None) -> dict:
        inputs, gaps = self._inputs(spec, audience)
        context = {"task_id": spec.task_id, "goal": spec.goal,
            "acceptance_criteria": list(spec.acceptance_criteria), "scope": spec.scope,
            "current_state": spec.state, "required_context": inputs["sources"],
            "constraints": inputs["constraints"], "legacy_constraints": inputs["legacy"]["mandatory"],
            "hypothesis_claims": list(spec.hypothesis_claims), "artifacts": inputs["artifacts"],
            "optional_context": {}, "legacy_context": []}
        available = min(spec.token_budget,
            spec.context_limit - spec.prefix_tokens - spec.tool_tokens - spec.output_reserve)
        mandatory_bytes = len(canonical(context).encode("utf-8"))
        if mandatory_bytes > available:
            gaps.append({"reason": "BUDGET_EXCEEDED", "required_bytes": mandatory_bytes,
                         "available_bytes": max(0, available)})
        excluded = []
        if not gaps:
            self._add_optional(context, spec, audience, available, inputs["legacy"]["optional"], excluded)
        context_text = canonical(context) if not gaps else None
        audit = {"status": "BLOCKED" if gaps else "READY", "task_id": spec.task_id, "attempt_id": attempt_id,
            "compiler_version": "v6-continuity", "blocked_reasons": sorted({gap["reason"] for gap in gaps}),
            "gaps": sorted(gaps, key=canonical), "required_refs": inputs["required"],
            "included_refs": sorted(inputs["sources"]), "excluded_items": excluded,
            "included_items": [{"ref": ref, "reason": item["role"]}
                               for ref, item in sorted(inputs["sources"].items())]
                + [{"ref": ref, "reason": item["role"]} for ref, item in context["optional_context"].items()]
                + [{"ref": item["legacy_id"], "reason": "legacy_reference"} for item in context["legacy_context"]]
                + [{"ref": item["legacy_id"], "reason": "certified_constraint"}
                   for item in context["legacy_constraints"]],
            "measurement": "context-utf8-bytes/v1", "mandatory_bytes": mandatory_bytes,
            "context_bytes": len(context_text.encode("utf-8")) if context_text is not None else 0,
            "host_available": max(0, available)}
        audit_ref = self.store.put("audit", audit)
        capsule_ref = None
        if context_text is not None:
            capsule_ref = self.store.put("capsule", {**context, "schema_version": "3",
                "audit_ref": audit_ref, "attempt_id": attempt_id, "execution_generation": generation,
                "base_revision": inputs["head"], "task_spec": spec.to_dict(),
                "audience": asdict(audience) if audience is not None else None})
        return {**audit, "audit_ref": audit_ref, "capsule_ref": capsule_ref, "context": context_text}

    def _add_optional(self, context: dict, spec: TaskSpec, audience: Audience | None,
                      available: int, legacy: list[dict], excluded: list[dict]) -> None:
        for ref in self._candidates(spec):
            if ref in context["required_context"]:
                continue
            try:
                item = self._source(ref, spec, audience)
                if (item["kind"] == "claim" and ref not in spec.optional_refs
                        and item["value"]["assessment"].get("revision_state") == "superseded"):
                    excluded.append({"ref": ref, "reason": "superseded"})
                    continue
            except AccessDenied:
                if ref in spec.optional_refs:
                    excluded.append({"ref": ref, "reason": "unavailable"})
                continue
            except _UNAVAILABLE:
                excluded.append({"ref": ref, "reason": "unavailable"})
                continue
            context["optional_context"][ref] = item
            if len(canonical(context).encode("utf-8")) > available:
                context["optional_context"].pop(ref)
                excluded.append({"ref": ref, "reason": "budget"})
        for item in legacy:
            context["legacy_context"].append(item)
            if len(canonical(context).encode("utf-8")) > available:
                context["legacy_context"].pop()
                excluded.append({"ref": item["legacy_id"], "reason": "budget"})

    def resume(self, task_id: str, scope: str, environment: dict, audience: Audience,
               *, limits: dict | None = None) -> dict:
        if audience.task_id != task_id:
            raise CognitiveError("audience does not match the task")
        allowed = {"token_budget", "context_limit", "prefix_tokens", "tool_tokens", "output_reserve"}
        if limits is not None and (not isinstance(limits, dict) or not limits.keys() <= allowed):
            raise CognitiveError("invalid context limits")
        with self.store.transaction():
            latest = self.continuity.latest(task_id, scope)
            if latest is None:
                raise CognitiveError("no task checkpoint exists")
            ref, checkpoint = latest
            if checkpoint["status"] != "active":
                return {"status": "FINISHED", "checkpoint_ref": ref}
            spec = replace(TaskSpec.from_dict(checkpoint["spec"]), environment=environment, **(limits or {}))
            result = self._compile(spec, audience.window_id, audience.generation, audience)
            return {**result, "checkpoint_ref": ref}

    def validate(self, capsule_ref: str) -> bool:
        try:
            capsule = self.store.get(capsule_ref, "capsule")
            if capsule["schema_version"] != "3":
                return False
            source = capsule["audience"]
            audience = Audience(**source) if source is not None else None
            spec = TaskSpec.from_dict(capsule["task_spec"])
            result = self.compile(spec, capsule["attempt_id"], capsule["execution_generation"], audience=audience)
            return result["capsule_ref"] == capsule_ref
        except (*_UNAVAILABLE, KeyError, TypeError):
            return False
