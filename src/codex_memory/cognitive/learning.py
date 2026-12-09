"""Evidence-bound task closeout and immutable experience revisions."""
from __future__ import annotations

from .contracts import CognitiveError, digest, strings, text
from .knowledge import Knowledge, matching_terms


class Learning:
    def __init__(self, knowledge: Knowledge):
        self.knowledge = knowledge
        self.store = knowledge.store

    def _method(self, scope: str, proposal: dict, refs: tuple[str, ...]) -> str:
        if set(proposal) - {"series", "predecessor", "problem", "terms", "steps", "checks",
                            "parameters", "limitations", "conditions", "environment_keys", "instance"}:
            raise CognitiveError("unknown method fields")
        series = text(proposal["series"], "series")
        problem = text(proposal["problem"], "problem")
        terms = strings(proposal["terms"], "terms")
        if not matching_terms(terms, " ".join(terms)):
            raise CognitiveError("method needs an explicit task-specific matching term")
        body = {"problem": problem, "terms": list(terms)}
        for field in ("steps", "checks", "parameters", "limitations"):
            body[field] = list(strings(proposal.get(field, ()), field))
        if not body["steps"] or not body["checks"]:
            raise CognitiveError("method needs steps and checks")
        conditions = proposal.get("conditions", {})
        if not isinstance(conditions, dict):
            raise CognitiveError("method conditions must be an object")
        keys = sorted(strings(proposal.get("environment_keys", tuple(conditions)), "environment_keys"))
        if not set(conditions) <= set(keys):
            raise CognitiveError("method environment keys must include its conditions")
        instance = proposal.get("instance", {})
        if not isinstance(instance, dict) or scope == "*" and instance:
            raise CognitiveError("shared methods cannot include a project instance")
        predecessor = proposal.get("predecessor")
        comparable = {"scope": scope, "series": series, "conditions": conditions, "method": body}
        def same_method(value: dict) -> bool:
            return (all(value.get(key) == item for key, item in comparable.items())
                    and value.get("environment_keys", []) == keys)
        if predecessor:
            prior = self.knowledge.source(predecessor, scope, "claim")
            if same_method(prior):
                return predecessor
        else:
            for ref, prior in self.store.objects("claim"):
                if same_method(prior):
                    self.knowledge.source(ref, scope, "claim")
                    return ref
        return self.knowledge.claim(problem, scope, series=series, predecessor=predecessor,
            evidence_refs=refs, method=body, conditions=conditions, environment_keys=tuple(keys) or None)

    def closeout(self, *, enabled: bool, task_id: str, scope: str, closeout_id: str,
                 outcome: str, environment: dict, evidence_refs: tuple[str, ...],
                 method: dict | None = None, failure: dict | None = None,
                 applied: dict[str, str] | None = None, check_ref: str | None = None) -> dict:
        """Consume a finalized host learning event. Local retries are idempotent."""
        if type(enabled) is not bool:
            raise CognitiveError("learning switch must be boolean")
        if not enabled:
            return {"status": "disabled"}
        for field, value in (("task_id", task_id), ("scope", scope), ("closeout_id", closeout_id)):
            text(value, field)
        if outcome not in {"completed", "failed"} or not isinstance(environment, dict):
            raise CognitiveError("closeout needs a terminal host outcome and environment")
        refs = strings(evidence_refs, "evidence_refs")
        if not refs:
            raise CognitiveError("closeout needs terminal evidence")
        self._terminal_evidence(refs, scope, task_id, outcome)
        if check_ref is not None:
            self._verified_check(check_ref, refs, scope, task_id, outcome, environment)
        if applied is not None and not isinstance(applied, dict):
            raise CognitiveError("application evidence must be keyed by exact revision")
        payload = {"outcome": outcome, "environment": environment, "evidence_refs": refs,
                   "method": method, "failure": failure, "applied": applied, "check_ref": check_ref}
        signature = digest(payload)
        subject = "learning-closeout:" + digest([scope, task_id, closeout_id])
        with self.store.transaction():
            for event in self.store.events(subject):
                if event["kind"] == "learning_closeout":
                    prior = event["payload"]
                    if prior["input_digest"] != signature:
                        raise CognitiveError("closeout ID was already bound to different evidence")
                    return prior["result"]
            result = self._closeout(scope, task_id, outcome, environment, refs,
                                    method, failure, applied or {}, check_ref)
            self.store.event("learning_closeout", subject, {"input_digest": signature, "result": result})
            return result

    def _terminal_evidence(self, refs: tuple[str, ...], scope: str, task_id: str, outcome: str) -> None:
        observed = False
        for ref in refs:
            self.knowledge.evidence(ref, scope)
            evidence = self.store.get(ref, "evidence")
            if evidence["source_type"] == "tool_execution":
                metadata = evidence["metadata"]
                if metadata.get("task_id") == task_id and metadata.get("task_outcome") == outcome:
                    observed = True
        if not observed:
            raise CognitiveError("closeout outcome has no matching observed host receipt")

    def _verified_check(self, check_ref: str, refs: tuple[str, ...], scope: str, task_id: str,
                        outcome: str, environment: dict) -> None:
        self.knowledge.evidence(check_ref, scope, source_type="tool_execution")
        metadata = self.store.get(check_ref, "evidence")["metadata"]
        if (check_ref not in refs or outcome != "completed" or metadata.get("task_id") != task_id
                or metadata.get("check_result") != "pass"
                or metadata.get("environment_fingerprint") != digest(environment)):
            raise CognitiveError("check is not a passing verification of this closeout environment")

    def _closeout(self, scope: str, task_id: str, outcome: str, environment: dict,
                  refs: tuple[str, ...], method: dict | None, failure: dict | None,
                  applied: dict[str, str], check_ref: str | None) -> dict:
        method_ref = None
        if method is not None:
            if outcome != "completed" or not isinstance(method, dict):
                raise CognitiveError("a method candidate needs a completed host task")
            method_ref = self._method(scope, method, refs)
            self.store.event("experience_saved", method_ref, {"scope": scope, "task_id": task_id,
                "evidence_refs": list(refs), "instance": method.get("instance", {})})
            if check_ref:
                self.knowledge._record_verification(method_ref, environment, scope, result="pass",
                    evidence_refs=(check_ref,), method="host-acceptance")
        failure_ref = None
        if failure is not None:
            if not isinstance(failure, dict):
                raise CognitiveError("failure report must be an object")
            failure_ref = self.knowledge.failure(scope=scope, task_id=task_id,
                environment=environment, evidence_refs=refs, **failure)
        for ref, proof in applied.items():
            record = self.knowledge.source(ref, scope, "claim")
            self.knowledge.evidence(proof, scope, source_type="tool_execution")
            meta = self.store.get(proof, "evidence")["metadata"]
            if "method" not in record or meta.get("applied_ref") != ref or meta.get("task_id") != task_id:
                raise CognitiveError("receipt does not establish application of this revision")
            self.store.event("experience_applied", ref, {"scope": scope, "task_id": task_id,
                "evidence_ref": proof, "outcome": outcome, "check_ref": check_ref})
        return {"status": "recorded", "method_ref": method_ref, "failure_ref": failure_ref,
                "applied": sorted(applied)}
