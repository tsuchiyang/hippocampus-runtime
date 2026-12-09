"""Fixed byte references and affirmative delivery receipts for host-provided context identities."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256

from .contracts import CognitiveError, canonical, digest, text
from .knowledge import Knowledge


@dataclass(frozen=True)
class Audience:
    task_id: str
    agent_id: str
    window_id: str
    generation: int

    def __post_init__(self) -> None:
        for field in ("task_id", "agent_id", "window_id"):
            text(getattr(self, field), field)
        if type(self.generation) is not int or self.generation < 0:
            raise CognitiveError("context generation must be a nonnegative integer")

    def key(self) -> str:
        return digest([self.task_id, self.agent_id, self.window_id, self.generation])


class References:
    def __init__(self, knowledge: Knowledge):
        self.knowledge = knowledge
        self.store = knowledge.store

    def _content(self, ref: str, scope: str) -> tuple[bytes, str, str]:
        kind = self.store.kind(ref)
        record = self.knowledge.source(ref, scope, kind)
        if kind == "evidence":
            data, kind_name, origin = self.knowledge.evidence(ref, scope), "evidence", record["source_ref"]
        elif kind == "claim" and "method" in record:
            for proof in record["evidence_refs"]:
                self.knowledge.evidence(proof, scope)
            data, kind_name, origin = canonical(record["method"]).encode("utf-8"), "method", record["series"]
        else:
            raise CognitiveError("reference does not designate readable content")
        if self.knowledge.authorize is not None:
            # The host can revoke a grant while the blob is being read.
            self.knowledge.source(ref, scope, kind)
            for proof in record.get("evidence_refs", ()):
                self.knowledge.source(proof, scope, "evidence")
        return data, kind_name, origin

    def describe(self, ref: str, scope: str) -> dict:
        data, kind, origin = self._content(ref, scope)
        return {"ref": ref, "revision": ref, "kind": kind, "source": origin,
                "sha256": sha256(data).hexdigest(), "byte_size": len(data), "unit": "byte"}

    def read(self, ref: str, scope: str, *, sha256_expected: str, start: int = 0,
             end: int | None = None) -> tuple[bytes, dict]:
        data, kind, origin = self._content(ref, scope)
        checksum = sha256(data).hexdigest()
        if sha256_expected != checksum:
            raise CognitiveError("reference digest does not match the pinned revision")
        end = len(data) if end is None else end
        if type(start) is not int or type(end) is not int or not 0 <= start <= end <= len(data):
            raise CognitiveError("invalid half-open byte range")
        fragment = data[start:end]
        return fragment, {"ref": ref, "revision": ref, "kind": kind, "source": origin,
                          "sha256": checksum, "unit": "byte", "start": start, "end": end,
                          "fragment_sha256": sha256(fragment).hexdigest(), "byte_size": len(data)}

    def confirm_delivery(self, ref: str, scope: str, audience: Audience, *, evidence_ref: str,
                         sha256_expected: str, start: int = 0, end: int | None = None) -> None:
        _, part = self.read(ref, scope, sha256_expected=sha256_expected, start=start, end=end)
        self.knowledge.evidence(evidence_ref, scope, source_type="tool_execution")
        evidence = self.store.get(evidence_ref, "evidence")
        payload = {"audience": audience.key(), "ref": ref, "sha256": part["sha256"],
                   "start": part["start"], "end": part["end"],
                   "fragment_sha256": part["fragment_sha256"]}
        if evidence["metadata"].get("delivered_content") != payload:
            raise CognitiveError("host receipt does not confirm delivery of this content")
        receipt = {**payload, "evidence_ref": evidence_ref, "scope": scope}
        with self.store.transaction():
            if not any(event["kind"] == "delivery_confirmed" and event["payload"] == receipt
                       for event in self.store.events(ref)):
                self.store.event("delivery_confirmed", ref, receipt)

    def visibility(self, description: dict, scope: str, audience: Audience | None) -> str:
        if audience is None:
            return "unconfirmed"
        ref = description["ref"]
        self.knowledge.source(ref, scope)
        for event in reversed(self.store.events(ref)):
            if event["kind"] != "delivery_confirmed":
                continue
            receipt = event["payload"]
            if (receipt["scope"] == scope and receipt["audience"] == audience.key()
                    and receipt["sha256"] == description["sha256"]
                    and receipt["start"] == 0 and receipt["end"] == description["byte_size"]):
                self.knowledge.evidence(receipt["evidence_ref"], scope, source_type="tool_execution")
                return "full_confirmed"
        return "unconfirmed"
