"""Failure records, explicit instruction provenance and environment assessments."""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
import re
from typing import Any
from unicodedata import normalize

from .contracts import CognitiveError, digest, number, strings, text
from .store import CognitiveStore
from .verification import execute_check


class AccessDenied(CognitiveError):
    """The current reader cannot access this record."""


Authorize = Callable[[str, str], bool]
_WEAK_TERMS = frozenset({
    "update", "change", "task", "edit", "fix", "file", "help",
    "更新", "修改", "任务", "处理", "修复", "文件", "帮我",
})


def matching_terms(terms: tuple[str, ...] | list[str], query: str) -> list[str]:
    """Match declared phrases literally. Weak terms alone never select a method."""
    query = normalize("NFKC", query).casefold()
    matches = []
    for term in terms:
        key = normalize("NFKC", term).casefold().strip()
        if len(key) < 2 or key in _WEAK_TERMS:
            continue
        pattern = re.escape(key)
        if key.isascii():
            pattern = r"(?<![a-z0-9_])" + pattern + r"(?![a-z0-9_])"
        if re.search(pattern, query):
            matches.append(term)
    return matches


def environment_key(record: dict, environment: dict) -> str:
    keys = record.get("environment_keys")
    if keys is None:
        return digest(environment)
    # Keep absence distinct from an explicit null.
    return digest({key: environment[key] for key in keys if key in environment})


def conditions_match(record: dict, environment: dict) -> bool:
    return all(key in environment and digest(environment[key]) == digest(value)
               for key, value in record.get("conditions", {}).items())


class Knowledge:
    def __init__(self, store: CognitiveStore, *, authorize: Authorize | None = None):
        self.store = store
        self.authorize = authorize

    def source(self, ref: str, scope: str, kind: str | None = None) -> dict:
        record = self.store.get(ref, kind)
        owner = record.get("scope", record.get("metadata", {}).get("scope"))
        if (owner is not None and owner not in {scope, "*"}
                or self.authorize is not None
                and (owner is None or self.authorize(ref, owner) is not True)):
            raise AccessDenied("record is outside the allowed scope")
        return record

    def evidence(self, ref: str, scope: str, *, source_type: str | None = None) -> bytes:
        record = self.source(ref, scope, "evidence")
        if source_type is not None and record["source_type"] != source_type:
            raise CognitiveError("evidence has the wrong source type")
        return self.store.evidence_bytes(ref)

    def claim(self, statement: str, scope: str, *, dependencies: tuple[str, ...] = (),
              time_sensitive: bool = False, review_after: float | None = None,
              evidence_refs: tuple[str, ...] = (), conditions: dict | None = None,
              environment_keys: tuple[str, ...] | None = None, series: str | None = None,
              predecessor: str | None = None, method: dict | None = None) -> str:
        text(statement, "statement")
        text(scope, "scope")
        if type(time_sensitive) is not bool:
            raise CognitiveError("time_sensitive must be boolean")
        if time_sensitive:
            number(review_after, "review_after", positive=True)
        elif review_after is not None:
            raise CognitiveError("non time-sensitive claim cannot expire by age")
        value = {"statement": statement, "scope": scope,
                 "dependencies": list(strings(dependencies, "dependencies")),
                 "time_sensitive": time_sensitive, "review_after": review_after}
        for key, item in (("series", series), ("predecessor", predecessor)):
            if item is not None:
                value[key] = text(item, key)
        if predecessor is not None:
            old = self.source(predecessor, scope, "claim")
            if series is None or old.get("series") != series or old["scope"] != scope:
                raise CognitiveError("claim revision must retain its series and scope")
        if conditions is not None:
            if not isinstance(conditions, dict):
                raise CognitiveError("conditions must be an object")
            strings(tuple(conditions), "condition keys")
            value["conditions"] = conditions
        if environment_keys is not None:
            keys = strings(environment_keys, "environment_keys")
            if not keys or not set(conditions or {}) <= set(keys):
                raise CognitiveError("environment keys must include the applicability conditions")
            value["environment_keys"] = sorted(keys)
        for ref in value["dependencies"]:
            self.source(ref, scope)
        refs = strings(evidence_refs, "evidence_refs")
        if refs:
            for ref in refs:
                self.evidence(ref, scope)
            value["evidence_refs"] = list(refs)
        if method is not None:
            if not refs or series is None:
                raise CognitiveError("a method needs a series and source evidence")
            value["method"] = method
        return self.store.put("claim", value)

    def _link_verification(self, claim: str, verification: str, record: dict,
                           environment: dict, scope: str) -> None:
        events = self.store.events(claim)
        if not any(event["kind"] == "claim_verification"
                   and event["payload"]["verification_ref"] == verification for event in events):
            self.store.event("claim_verification", claim, {"verification_ref": verification,
                             "environment": environment_key(record, environment), "scope": scope})

    def verify(self, claim: str, environment: dict, scope: str, argv: list[str],
               cwd: Path, *, timeout: float = 30, failure_is_refutation: bool = False) -> str:
        record = self.source(claim, scope, "claim")
        self._check_environment(record, environment)
        verification = execute_check(self.store, subject_ref=claim, environment=environment,
                                     scope=scope, argv=argv, cwd=cwd, timeout=timeout,
                                     failure_is_refutation=failure_is_refutation)
        with self.store.transaction():
            self._link_verification(claim, verification, record, environment, scope)
        return verification

    @staticmethod
    def _check_environment(record: dict, environment: dict) -> None:
        if (not conditions_match(record, environment)
                or not set(record.get("environment_keys", ())) <= environment.keys()):
            raise CognitiveError("verification requires the claim's applicable environment")

    def record_verification(self, claim: str, environment: dict, scope: str, *,
                            result: str, evidence_refs: tuple[str, ...], method: str,
                            failure_is_refutation: bool = False) -> str:
        """Persist a trusted host's observed check. The host owns check execution."""
        refs = strings(evidence_refs, "evidence_refs")
        for ref in refs:
            proof = self.source(ref, scope, "evidence")
            if proof["metadata"].get("verification_subject") != claim:
                raise CognitiveError("observed verification is not bound to this claim")
        with self.store.transaction():
            return self._record_verification(claim, environment, scope, result=result,
                evidence_refs=refs, method=method, failure_is_refutation=failure_is_refutation)

    def _record_verification(self, claim: str, environment: dict, scope: str, *,
                             result: str, evidence_refs: tuple[str, ...], method: str,
                             failure_is_refutation: bool = False) -> str:
        record = self.source(claim, scope, "claim")
        self._check_environment(record, environment)
        refs = strings(evidence_refs, "evidence_refs")
        if (not refs or result not in {"pass", "fail", "inconclusive"}
                or type(failure_is_refutation) is not bool):
            raise CognitiveError("invalid verification outcome or evidence")
        for ref in refs:
            self.evidence(ref, scope, source_type="tool_execution")
            metadata = self.store.get(ref, "evidence")["metadata"]
            if (metadata.get("check_result") != result
                    or metadata.get("environment_fingerprint") != digest(environment)):
                raise CognitiveError("observed check result or environment does not match")
        performed_at = max(self.store.get(ref, "evidence")["collected_at"] for ref in refs)
        verification = self.store.put("verification", {
            "subject_ref": claim, "environment": environment, "scope": scope,
            "result": result, "evidence_refs": list(refs), "method": text(method, "method"),
            "performed_at": performed_at, "failure_is_refutation": failure_is_refutation,
            "limitations": "The trusted host provides the observed result and acceptance contract.",
        })
        self._link_verification(claim, verification, record, environment, scope)
        return verification

    def review_due(self, claim: str, environment: dict, scope: str, *, reason: str,
                   stale: bool = False, evidence_refs: tuple[str, ...] = ()) -> None:
        record = self.source(claim, scope, "claim")
        if type(stale) is not bool:
            raise CognitiveError("stale must be boolean")
        refs = strings(evidence_refs, "evidence_refs")
        for ref in refs:
            self.evidence(ref, scope)
        with self.store.transaction():
            self.store.event("review_due", claim, {"environment": environment_key(record, environment),
                "scope": scope, "reason": text(reason, "reason"), "stale": stale, "evidence_refs": list(refs)})

    def _series_state(self, claim: str, record: dict, environment: dict) -> str:
        series = record.get("series")
        if series is None:
            return "current"
        rows = [(ref, item) for ref, item in self.store.objects("claim")
                if item.get("series") == series and item["scope"] == record["scope"]
                and conditions_match(item, environment)
                and set(item.get("environment_keys", ())) <= environment.keys()]
        replaced = {item.get("predecessor") for _, item in rows}
        if claim in replaced:
            return "superseded"
        return "conflict" if sum(ref not in replaced for ref, _ in rows) > 1 else "current"

    def assess(self, claim: str, environment: dict, scope: str, *,
               _ancestors: frozenset[str] = frozenset()) -> dict[str, Any]:
        if claim in _ancestors:
            raise CognitiveError("cyclic claim dependencies")
        record = self.store.get(claim, "claim")
        fingerprint = environment_key(record, environment)
        result = {"claim_id": claim, "environment": fingerprint, "scope": scope,
                  "validity": "unknown", "applicability": "applicable", "review_state": "current",
                  "use_status": "revalidate_first", "verification_refs": [], "reason": "no verification",
                  "policy_version": "v2"}
        try:
            self.source(claim, scope, "claim")
        except AccessDenied:
            return {**result, "applicability": "not_applicable", "use_status": "blocked",
                    "reason": "scope or access mismatch"}
        for ref in record.get("evidence_refs", ()):
            self.evidence(ref, scope)
        if (not conditions_match(record, environment)
                or not set(record.get("environment_keys", ())) <= environment.keys()):
            return {**result, "applicability": "environment_changed", "review_state": "review_due",
                    "reason": "applicability condition changed or is missing"}
        dependencies_current = True
        for ref in record["dependencies"]:
            kind = self.store.kind(ref)
            self.source(ref, scope, kind)
            if kind == "evidence":
                self.evidence(ref, scope)
            if kind == "claim":
                dependency = self.assess(ref, environment, scope, _ancestors=_ancestors | {claim})
                dependencies_current &= dependency["use_status"] == "allow_direct"
        validity, review, refs, reason = "unknown", "current", [], "no verification"
        performed_at = None
        events = self.store.events(claim)
        for event in events:
            payload = event["payload"]
            if payload.get("environment") != fingerprint or payload.get("scope") != scope:
                continue
            if event["kind"] == "claim_verification":
                verification_ref = payload["verification_ref"]
                verification = self.source(verification_ref, scope, "verification")
                if (verification["subject_ref"] != claim
                        or environment_key(record, verification["environment"]) != fingerprint):
                    raise CognitiveError("verification binding does not match claim")
                for evidence in verification["evidence_refs"]:
                    self.evidence(evidence, scope)
                refs.append(verification_ref)
                reason = verification["result"]
                if reason == "pass":
                    validity, review = "verified", "current"
                    performed_at = verification["performed_at"]
                elif reason == "fail" and verification["failure_is_refutation"]:
                    validity, review = "failed", "current"
                    performed_at = None
                else:
                    review = "review_due"
            elif event["kind"] == "review_due":
                for evidence in payload["evidence_refs"]:
                    self.evidence(evidence, scope)
                review, reason = "review_due", payload["reason"]
                if payload["stale"] and validity != "failed":
                    validity = "stale"
        if (record["time_sensitive"] and performed_at is not None
                and self.store.clock() >= performed_at + record["review_after"]):
            review, reason = "review_due", "time-sensitive rule due"
        if not dependencies_current:
            review, reason = "review_due", "claim dependency requires verification"
        revision = self._series_state(claim, record, environment)
        if any(event["kind"] == "superseded" for event in events):
            revision = "superseded"
        use = "allow_direct" if validity == "verified" and review == "current" else "revalidate_first"
        if validity == "failed" or revision == "superseded":
            use = "reference_only"
        elif revision == "conflict":
            review, use, reason = "review_due", "revalidate_first", "concurrent applicable revisions"
        return {**result, "validity": validity, "review_state": review, "use_status": use,
                "verification_refs": refs, "reason": reason, "revision_state": revision}

    def constraint(self, statement: str, scope: str, evidence: str) -> str:
        original = self.source(evidence, scope, "evidence")
        raw = self.evidence(evidence, scope, source_type="user_instruction").decode("utf-8")
        if text(statement, "constraint").strip() != raw.strip():
            raise CognitiveError("constraint must preserve the complete original instruction")
        return self.store.put("constraint", {"statement": statement, "scope": text(scope, "scope"),
            "evidence_ref": evidence, "authority_ref": original["source_ref"]})

    def supersede_constraint(self, old: str, statement: str, evidence: str) -> str:
        with self.store.transaction():
            previous = self.store.get(old, "constraint")
            replacement = self.constraint(statement, previous["scope"], evidence)
            if replacement == old:
                return old
            if any(event["kind"] == "constraint_superseded" for event in self.store.events(replacement)):
                raise CognitiveError("a retired constraint cannot be reactivated")
            successors = [event["payload"]["replacement"] for event in self.store.events(old)
                          if event["kind"] == "constraint_superseded"]
            if successors:
                if replacement not in successors:
                    raise CognitiveError("constraint already superseded")
            else:
                self.store.event("constraint_superseded", old, {"replacement": replacement, "evidence_ref": evidence})
            return replacement

    def constraints(self, scope: str) -> list[tuple[str, dict]]:
        result = []
        for identifier, record in self.store.objects("constraint"):
            if record["scope"] in {"*", scope} and not any(
                    event["kind"] == "constraint_superseded" for event in self.store.events(identifier)):
                self.source(identifier, scope, "constraint")
                raw = self.evidence(record["evidence_ref"], scope, source_type="user_instruction")
                if raw.decode("utf-8").strip() != record["statement"].strip():
                    raise CognitiveError("constraint no longer matches its original evidence")
                result.append((identifier, record))
        return result

    def failure(self, observed: str, scope: str, evidence_refs: tuple[str, ...], *,
                reason: str, revisit_when: str, failed_hypothesis: str | None = None,
                task_id: str | None = None, attempt_id: str | None = None,
                artifact_snapshot_ref: str | None = None,
                environment: dict | None = None, verification_refs: tuple[str, ...] = (),
                goal: str | None = None, action: str | None = None,
                cause: str = "unknown", alternatives: tuple[str, ...] = (),
                terms: tuple[str, ...] = (), conditions: dict | None = None) -> str:
        for field, value in (("observed", observed), ("scope", scope), ("reason", reason),
                             ("revisit_when", revisit_when)):
            text(value, field)
        refs = strings(evidence_refs, "evidence_refs")
        if not refs or cause not in {"unknown", "suspected", "verified"}:
            raise CognitiveError("failure needs evidence and a valid cause state")
        for ref in refs:
            self.evidence(ref, scope)
        checks = strings(verification_refs, "verification_refs")
        for ref in checks:
            check = self.source(ref, scope, "verification")
            for proof in check["evidence_refs"]:
                self.evidence(proof, scope, source_type="tool_execution")
        if cause == "verified":
            diagnostics = [self.store.get(ref, "verification") for ref in checks]
            if not any(check["result"] == "pass" and check["environment"] == environment
                       and self.source(check["subject_ref"], scope, "claim")["statement"] == reason
                       for check in diagnostics):
                raise CognitiveError("a verified cause requires a passing diagnostic for the stated cause")
        if artifact_snapshot_ref:
            self.store.get(artifact_snapshot_ref, "manifest")
        if conditions is not None and (not isinstance(conditions, dict)
                                       or not conditions_match({"conditions": conditions}, environment or {})):
            raise CognitiveError("failure conditions must describe the observed environment")
        return self.store.put("failure", {"observed_behavior": observed, "scope": scope,
            "evidence_refs": list(refs), "failure_reason": reason, "reason_verified": cause == "verified",
            "revisit_when": revisit_when, "failed_hypothesis": failed_hypothesis,
            "task_id": task_id, "attempt_id": attempt_id, "created_at": self.store.clock(),
            "artifact_snapshot_ref": artifact_snapshot_ref, "environment": environment,
            "verification_refs": list(checks), "goal": goal, "action": action, "cause": cause,
            "alternatives": list(strings(alternatives, "alternatives")),
            "terms": list(strings(terms, "terms")), "conditions": conditions or {}})

    def failures(self, scope: str, query: str = "", *, environment: dict | None = None) -> list[tuple[str, dict]]:
        rows = []
        for ref, item in self.store.objects("failure"):
            try:
                self.source(ref, scope, "failure")
            except AccessDenied:
                continue
            if environment is not None and not conditions_match(item, environment):
                continue
            terms = item.get("terms") or tuple(re.findall(r"[\w.-]+", item["observed_behavior"]))
            matches = matching_terms(terms, query)
            if not query or matches:
                rows.append((ref, item, len(matches)))
        rows.sort(key=lambda row: (-row[2], -row[1].get("created_at", 0), row[0]))
        return [(ref, item) for ref, item, _ in rows]
