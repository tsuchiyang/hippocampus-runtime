from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from io import StringIO
import json
import subprocess
from threading import Barrier

import pytest

from codex_memory.blob_store import BlobRef
from codex_memory.cli import main
from codex_memory.cognitive.compiler import Compiler
from codex_memory.cognitive.continuity import Continuity
from codex_memory.cognitive.contracts import CognitiveError, TaskSpec, digest
from codex_memory.cognitive.knowledge import AccessDenied, Knowledge
from codex_memory.cognitive.learning import Learning
from codex_memory.cognitive.references import Audience, References
from codex_memory.cognitive.store import CognitiveStore


SCOPE = "fixture-project"
ENV = {"package_type": "node", "entry": "src/index.cjs", "tool_version": "A"}
CONSTRAINT = "不得发布。必须保留 UTF-8 原文，不得提交任何网络请求。"


def observed(store, label, *, scope=SCOPE, data=None, **metadata):
    return store.evidence(data if data is not None else label.encode("utf-8"),
                          source_type="tool_execution", source_ref="fixture:" + label,
                          producer="fixture-host", scope=scope, occurrence_id=label, **metadata)


def learn(store, task, *, environment=ENV, proposal=None, **kwargs):
    receipt = observed(store, "check-" + task, task_id=task, task_outcome="completed",
                       check_result="pass", environment_fingerprint=digest(environment))
    return Learning(Knowledge(store)).closeout(enabled=True, task_id=task, scope=SCOPE,
        closeout_id="close-" + task, outcome="completed", environment=environment,
        evidence_refs=(receipt,), method=proposal, check_ref=receipt, **kwargs)


def proposal(**changes):
    value = {"series": "node-entry", "problem": "Locate the Node package entry",
             "terms": ["Node package entry", "包入口"], "steps": ["Read the package manifest", "Inspect its active entry"],
             "checks": ["Run the fixture's manifest and export check"],
             "parameters": ["Use the current package's entry and test names"],
             "limitations": ["Use only for the declared Node layout"],
             "conditions": {"package_type": "node"}, "environment_keys": ["package_type", "entry"]}
    value.update(changes)
    return value


def task(**changes):
    fields = {"task_id": "upgrade", "scope": SCOPE, "environment": ENV,
              "goal": "修复 Node 包入口", "acceptance_criteria": ("Run the local tests",)}
    fields.update(changes)
    return TaskSpec(**fields)


def constraint(store, **kwargs):
    original = store.evidence(CONSTRAINT.encode("utf-8"), source_type="user_instruction",
                              source_ref="fixture:instruction", scope=SCOPE, **kwargs)
    return Knowledge(store).constraint(CONSTRAINT, SCOPE, original)


def test_occurrence_identity_and_exact_raw_reference(tmp_path):
    with CognitiveStore(tmp_path) as store:
        raw = "前缀：📦\r\n末尾\x00".encode("utf-8")
        ref = observed(store, "utf8", data=raw)
        store.clock = lambda: 123
        assert observed(store, "utf8", data=raw) == ref
        with pytest.raises(CognitiveError, match="already bound"):
            observed(store, "utf8", data=raw + b"!")
        references = References(Knowledge(store))
        descriptor = references.describe(ref, SCOPE)
        fragment, part = references.read(ref, SCOPE, sha256_expected=descriptor["sha256"], start=1, end=10)
        assert fragment == raw[1:10] and part["unit"] == "byte"
        with pytest.raises(CognitiveError, match="pinned revision"):
            references.read(ref, SCOPE, sha256_expected="0" * 64)
        with pytest.raises(CognitiveError, match="byte range"):
            references.read(ref, SCOPE, sha256_expected=descriptor["sha256"], start=True)
        with pytest.raises(AccessDenied):
            references.describe(ref, "other-project")


def test_receipt_verification_is_bound_to_claim_outcome_and_environment(tmp_path):
    with CognitiveStore(tmp_path) as store:
        knowledge = Knowledge(store)
        claim = knowledge.claim("entry resolves", SCOPE, environment_keys=["entry"])
        receipt = observed(store, "unrelated", check_result="pass", environment_fingerprint=digest(ENV))
        fields = {"environment": ENV, "scope": SCOPE, "result": "pass", "evidence_refs": (receipt,),
                  "method": "node:assert"}
        with pytest.raises(CognitiveError, match="bound to this claim"):
            knowledge.record_verification(claim, **fields)
        receipt = observed(store, "node-assert", check_result="pass", verification_subject=claim,
                           environment_fingerprint=digest(ENV))
        fields["evidence_refs"] = (receipt,)
        with pytest.raises(CognitiveError, match="result or environment"):
            knowledge.record_verification(claim, **(fields | {"result": "fail"}))
        first = knowledge.record_verification(claim, **fields)
        assert knowledge.record_verification(claim, **fields) == first
        assert len(store.events(claim)) == 1
        assert knowledge.assess(claim, ENV | {"tool_version": "B"}, SCOPE)["use_status"] == "allow_direct"
        assert knowledge.assess(claim, ENV | {"entry": "src/new.cjs"}, SCOPE)["use_status"] == "revalidate_first"
        assert knowledge.assess(claim, {"package_type": "node"}, SCOPE)["review_state"] == "review_due"


def test_one_closeout_learns_and_exact_retry_and_reuse_keep_revision(tmp_path):
    with CognitiveStore(tmp_path) as store:
        first = learn(store, "first", proposal=proposal())
        ref = first["method_ref"]
        assert learn(store, "first", proposal=proposal()) == first
        assert Knowledge(store).assess(ref, ENV, SCOPE)["use_status"] == "allow_direct"
        applied = observed(store, "applied", task_id="second", applied_ref=ref)
        assert learn(store, "second", proposal=proposal(predecessor=ref),
                     applied={ref: applied})["method_ref"] == ref
        assert len(store.objects("claim")) == 1
        events = store.events(ref)
        assert sum(e["kind"] == "experience_saved" for e in events) == 2
        assert sum(e["kind"] == "experience_applied" for e in events) == 1
        with pytest.raises(CognitiveError, match="does not establish application"):
            learn(store, "wrong-task", proposal=proposal(predecessor=ref), applied={ref: applied})
        assert sum(e["kind"] == "experience_saved" for e in store.events(ref)) == 2
        assert Learning(Knowledge(store)).closeout(enabled=False, task_id="ignored", scope=SCOPE,
            closeout_id="off", outcome="completed", environment=ENV, evidence_refs=()) == {"status": "disabled"}


def test_revisions_keep_old_content_and_concurrent_heads(tmp_path):
    with CognitiveStore(tmp_path) as store:
        ref = learn(store, "old", proposal=proposal())["method_ref"]
        old = References(Knowledge(store)).describe(ref, SCOPE)
    barrier = Barrier(2)
    new_env = ENV | {"entry": "lib/release.cjs"}

    def branch(index):
        with CognitiveStore(tmp_path) as store:
            barrier.wait(timeout=10)
            return learn(store, f"branch-{index}", environment=new_env,
                         proposal=proposal(predecessor=ref,
                                           steps=[f"Read manifest and inspect layout {index}"]))["method_ref"]

    with ThreadPoolExecutor(max_workers=2) as executor:
        heads = list(executor.map(branch, (0, 1)))
    assert len(set(heads)) == 2
    with CognitiveStore(tmp_path) as store:
        knowledge = Knowledge(store)
        for head in heads:
            assessment = knowledge.assess(head, new_env, SCOPE)
            assert assessment["revision_state"] == "conflict"
            assert assessment["use_status"] == "revalidate_first"
            assert store.get(head)["predecessor"] == ref
        assert References(knowledge).describe(ref, SCOPE) == old
        assert knowledge.assess(ref, new_env, SCOPE)["use_status"] != "allow_direct"


def test_failure_book_preserves_uncertain_cause_and_rejects_weak_match(tmp_path):
    with CognitiveStore(tmp_path) as store:
        knowledge = Knowledge(store)
        reason = "upstream operation was inconclusive"
        receipt = observed(store, "h3-timeout-op", task_id="failure", task_outcome="failed")
        failure = Learning(knowledge).closeout(enabled=True, task_id="failure", scope=SCOPE,
            closeout_id="offline-fixture", outcome="failed", environment=ENV, evidence_refs=(receipt,),
            failure={"observed": "Legacy write stalled after a transport timeout", "reason": reason,
                     "goal": "Finish local change", "action": "Wait for the same H3 operation",
                     "cause": "unknown", "terms": ["Legacy write", "更新"],
                     "conditions": {"tool_version": "A"},
                     "alternatives": ["Query the original operation ID"],
                     "revisit_when": "The original operation returns an authoritative receipt"})["failure_ref"]
        assert knowledge.failures(SCOPE, "更新议程", environment=ENV) == []
        assert knowledge.failures("other-project", "Legacy write", environment=ENV) == []
        assert knowledge.failures(SCOPE, "Legacy write", environment=ENV | {"tool_version": "B"}) == []
        matched = Compiler(store).compile(task(goal="Investigate Legacy write"), "w1", 1)
        entry = json.loads(matched["context"])["optional_context"][failure]
        assert entry["role"] == "reference_only"
        assert entry["value"]["cause"] == "unknown" and entry["value"]["reason_verified"] is False
        assert store.evidence_bytes(entry["value"]["evidence_refs"][0]) == b"h3-timeout-op"
        with pytest.raises(CognitiveError, match="passing diagnostic"):
            knowledge.failure("assumption failed", SCOPE, (receipt,), reason=reason,
                              revisit_when="next check", cause="verified")


def test_resume_preserves_goal_required_work_evidence_and_original_unknown_id(tmp_path):
    with CognitiveStore(tmp_path) as store:
        rule = constraint(store)
        pin = learn(store, "first", proposal=proposal())["method_ref"]
        complete = observed(store, "initial-read", operation_id="read-manifest", outcome="confirmed")
        partial = observed(store, "terminal-unavailable", operation_id="h3-43", outcome="unknown")
        completed = {"id": "read-manifest", "summary": "Read active entry from package.json", "evidence_ref": complete}
        unknown = {"id": "h3-43", "summary": "Query the original host operation ID", "evidence_ref": partial}
        spec = task(state={"completed": [completed], "unknown_operations": [unknown],
                          "pending": ["Verify export type"], "next_steps": ["Query h3-43"],
                          "in_progress": ["Independent test"], "pinned": [pin], "hypotheses": ["export may be null"]})
        history = Continuity(Knowledge(store))
        first = history.save(spec, previous=None)
        assert history.save(spec, previous=None) == first
        with pytest.raises(CognitiveError, match="unresolved operation"):
            history.save(replace(spec, state=spec.state | {"unknown_operations": []}), previous=first)
        with pytest.raises(CognitiveError, match="task requirement or pinned"):
            history.save(replace(spec, acceptance_criteria=("Run something else",)), previous=first)

    with CognitiveStore(tmp_path) as store:
        compiler = Compiler(store)
        audience = Audience(spec.task_id, "peer-two", "window-two", 2)
        resumed = compiler.resume(spec.task_id, SCOPE, ENV, audience)
        assert resumed["status"] == "READY" and resumed["checkpoint_ref"] == first
        context = json.loads(resumed["context"])
        assert context["goal"] == spec.goal
        assert context["current_state"] == spec.state
        assert context["required_context"][rule]["value"]["statement"] == CONSTRAINT
        assert context["required_context"][pin]["value"]["visibility"] == "unconfirmed"
        assert store.evidence_bytes(complete) == b"initial-read"
        too_small = compiler.resume(spec.task_id, SCOPE, ENV, audience, limits={"token_budget": 4})
        assert too_small["context"] is None and too_small["capsule_ref"] is None
        assert "BUDGET_EXCEEDED" in too_small["blocked_reasons"]
        assert any(gap.get("required_bytes", 0) > 4 for gap in too_small["gaps"])
        assert compiler.resume(spec.task_id, SCOPE, ENV, audience)["context"] == resumed["context"]

        proof = observed(store, "other-write", operation_id="h3-44", outcome="confirmed")
        draft = spec.state | {"unknown_operations": [],
            "resolved_operations": [{"id": "h3-43", "summary": "Completed", "evidence_ref": proof}]}
        with pytest.raises(CognitiveError, match="does not match its host ID"):
            compiler.continuity.save(replace(spec, state=draft), previous=first)
        proof = observed(store, "same-write", operation_id="h3-43", outcome="confirmed")
        draft["resolved_operations"][0]["evidence_ref"] = proof
        finish = observed(store, "finished", task_id=spec.task_id, task_outcome="completed")
        final = compiler.continuity.save(replace(spec, state=draft), previous=first,
                                         status="finished", finish_evidence=finish)
        assert compiler.resume(spec.task_id, SCOPE, ENV, audience) == {"status": "FINISHED", "checkpoint_ref": final}


def test_checkpoint_transaction_crash_and_concurrent_checkpoints(tmp_path, monkeypatch):
    with CognitiveStore(tmp_path) as store:
        continuity = Continuity(Knowledge(store))
        first = continuity.save(task(), previous=None)
        append = store.event
        def crash(*args):
            append(*args)
            raise OSError("fault after history insert")
        monkeypatch.setattr(store, "event", crash)
        with pytest.raises(OSError, match="fault"):
            continuity.save(task(state={"pending": ["mutation"]}), previous=first)
    with CognitiveStore(tmp_path) as store:
        assert Continuity(Knowledge(store)).latest("upgrade", SCOPE)[0] == first
        assert len(store.objects("task_progress")) == 1
    barrier = Barrier(2)
    def race(index):
        with CognitiveStore(tmp_path) as store:
            barrier.wait(timeout=10)
            try:
                return Continuity(Knowledge(store)).save(task(state={"pending": [f"option-{index}"]}), previous=first)
            except CognitiveError as error:
                return str(error)
    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(race, (0, 1)))
    assert sum(result.startswith("task_progress-") for result in results) == 1
    assert "checkpoint revision changed or was closed" in results


def test_visibility_is_exact_and_rechecks_revocation_and_compaction(tmp_path):
    with CognitiveStore(tmp_path) as store:
        revoked = set()
        knowledge = Knowledge(store, authorize=lambda ref, scope: ref not in revoked and scope == SCOPE)
        refs = References(knowledge)
        revision = learn(store, "trace", proposal=proposal())["method_ref"]
        original = refs.describe(revision, SCOPE)
        audience = Audience("t", "agent-1", "window", 1)
        reader = Audience("t", "agent-2", "window", 1)
        compacted = replace(audience, generation=2)
        args = {"sha256_expected": original["sha256"]}
        body, partial = refs.read(revision, SCOPE, **args, end=4)
        assert body and refs.visibility(original, SCOPE, audience) == "unconfirmed"

        def receipt(label, fragment):
            return observed(store, label, delivered_content={"audience": audience.key(),
                **{key: fragment[key] for key in ("ref", "sha256", "start", "end", "fragment_sha256")}})
        proof = receipt("partial", partial)
        with pytest.raises(CognitiveError, match="does not confirm"):
            refs.confirm_delivery(revision, SCOPE, audience, evidence_ref=proof, **args)
        refs.confirm_delivery(revision, SCOPE, audience, evidence_ref=proof, **args, end=4)
        assert refs.visibility(original, SCOPE, audience) == "unconfirmed"
        body, full = refs.read(revision, SCOPE, **args)
        proof = receipt("full", full)
        refs.confirm_delivery(revision, SCOPE, audience, evidence_ref=proof, **args)
        assert refs.visibility(original, SCOPE, audience) == "full_confirmed"
        assert refs.visibility(original, SCOPE, compacted) == refs.visibility(original, SCOPE, reader) == "unconfirmed"
        assert refs.read(revision, SCOPE, **args)[0] == body
        # Revocation is provided by the host on the next read.
        revoked.add(revision)
        with pytest.raises(AccessDenied):
            refs.read(revision, SCOPE, **args)


def test_optional_catalog_blocks_stale_adoption_and_preserves_audited_budget(tmp_path):
    with CognitiveStore(tmp_path) as store:
        compiler = Compiler(store)
        ref = learn(store, "discovery", proposal=proposal())["method_ref"]
        unrelated = compiler.compile(task(goal="更新排期"), "w1", 0)
        assert ref not in json.loads(unrelated["context"])["optional_context"]
        folded = compiler.compile(task(environment=ENV | {"entry": "src/new.cjs"}), "w1", 0)
        candidate = json.loads(folded["context"])["optional_context"][ref]
        assert candidate["value"]["assessment"]["use_status"] == "revalidate_first"
        assert candidate["role"] == "reference_only"
        assert "steps" not in candidate["value"]
        spec = task(premise_claims=(ref,), environment=ENV | {"entry": "src/new.cjs"})
        assert compiler.compile(spec, "w1", 0)["blocked_reasons"] == ["REVALIDATION_REQUIRED"]
        room = compiler.compile(task(), "w1", 0)
        exact = compiler.compile(task(token_budget=room["mandatory_bytes"]), "w1", 0)
        assert exact["status"] == "READY" and exact["context_bytes"] == room["mandatory_bytes"]
        assert exact["excluded_items"] == [{"ref": ref, "reason": "budget"}]


def test_revoked_or_corrupt_required_evidence_never_keeps_certified_context(tmp_path):
    with CognitiveStore(tmp_path) as store:
        ref = constraint(store)
        proof = store.get(ref)["evidence_ref"]
        denied = Compiler(store, authorize=lambda ident, scope: ident != proof)
        answer = denied.compile(task(), "w", 1)
        assert answer["context"] is None and "UNREADABLE_SOURCE" in answer["blocked_reasons"]
        compiled = Compiler(store)
        before = compiled.compile(task(), "w", 1)["capsule_ref"]
        assert compiled.validate(before)
        store.blobs.path_for(BlobRef(**store.get(proof)["blob"])).write_bytes(b"corrupted")
        assert not compiled.validate(before)
        assert compiled.compile(task(), "w", 1)["status"] == "BLOCKED"


def test_normal_cli_rejects_duplicate_authority_fields_and_preserves_utf8(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True, capture_output=True)
    def run(op, request):
        stdout, stderr = StringIO(), StringIO()
        code = main(["cognitive", op], StringIO(request), stdout, stderr)
        return code, stdout.getvalue(), stderr.getvalue()
    envelope = {"cwd": str(tmp_path), "scope": SCOPE,
                "payload": {"text": CONSTRAINT, "source_type": "user_instruction",
                            "source_ref": "fixture:prompt", "occurrence_id": "t0"}}
    raw = json.dumps(envelope, ensure_ascii=False)
    assert run("evidence", raw.replace('"scope":', '"scope":"spoof","scope":'))[0] == 2
    code, out, err = run("evidence", raw)
    assert code == 0 and not err
    evidence = json.loads(out)["ref"]
    with CognitiveStore(tmp_path) as store:
        assert store.evidence_bytes(evidence).decode("utf-8") == CONSTRAINT


def test_compiler_resends_required_full_bytes_after_compaction(tmp_path, monkeypatch):
    with CognitiveStore(tmp_path) as store:
        proof = observed(store, "selected-source", data="精确原文 📦".encode())
        reader = Compiler(store)
        audience = Audience("upgrade", "agent", "window", 1)
        spec = task(required_refs=(proof,))

        def rendered(identity):
            result = reader.compile(spec, identity.window_id, identity.generation, audience=identity)
            return json.loads(result["context"])["required_context"][proof]["value"]

        before = rendered(audience)
        assert before["text"] == "精确原文 📦"
        _, full = reader.references.read(proof, SCOPE, sha256_expected=before["sha256"])
        receipt = observed(store, "delivered", delivered_content={"audience": audience.key(),
            **{key: full[key] for key in ("ref", "sha256", "start", "end", "fragment_sha256")}})
        reader.references.confirm_delivery(proof, SCOPE, audience, evidence_ref=receipt,
                                          sha256_expected=before["sha256"])
        assert "text" not in rendered(audience)
        assert rendered(replace(audience, generation=2))["text"] == before["text"]
        assert rendered(replace(audience, agent_id="second-agent"))["text"] == before["text"]

        revoked = False
        governed = References(Knowledge(store, authorize=lambda ref, scope: not revoked))
        original = store.blobs.read

        def read_and_revoke(ref):
            nonlocal revoked
            data = original(ref)
            revoked = True
            return data

        monkeypatch.setattr(store.blobs, "read", read_and_revoke)
        with pytest.raises(AccessDenied):
            governed.read(proof, SCOPE, sha256_expected=before["sha256"])
