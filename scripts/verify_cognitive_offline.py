"""Offline installed-wheel compatibility, process recovery and context cost checks."""
from __future__ import annotations

from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
from time import perf_counter

from codex_memory.cognitive.compiler import Compiler
from codex_memory.cognitive.continuity import Continuity
from codex_memory.cognitive.contracts import TaskSpec
from codex_memory.cognitive.knowledge import Knowledge, matching_terms
from codex_memory.cognitive.references import Audience
from codex_memory.cognitive.store import CognitiveStore


def call(executable: Path, cwd: Path, *args: str, request: dict | None = None) -> bytes:
    return subprocess.run([str(executable), *args], cwd=cwd,
        input=json.dumps(request).encode() if request is not None else b"",
        capture_output=True, check=True, timeout=45,
        env={**os.environ, "PYTHONIOENCODING": "utf-8"}).stdout


def repo(path: Path) -> None:
    path.mkdir()
    subprocess.run(["git", "init", "-q", str(path)], capture_output=True, check=True)
    (path / "fixture.txt").write_text("local verification\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(path), "add", "fixture.txt"], capture_output=True, check=True)
    subprocess.run(["git", "-C", str(path), "-c", "user.name=Runtime Fixture",
        "-c", "user.email=fixture@example.invalid", "commit", "-qm", "seed"],
        capture_output=True, check=True)


def source_hash(path: Path) -> str:
    with path.open("rb") as stream:
        from hashlib import file_digest
        return file_digest(stream, "sha256").hexdigest()


def public_roundtrip(old: Path, new: Path, cwd: Path) -> dict:
    repo(cwd)
    scope = str(cwd)
    scope_args = ("--scope", "project", "--scope-key", scope)
    original = json.loads(call(old, cwd, "record", "propose", "--type", "decision", *scope_args,
        "--topic-key", "fixture.storage", "--statement", "Keep the existing SQLite ledger. 汉字",
        "--idempotency-key", "fixture-propose"))
    record_id = original["record_id"]
    call(old, cwd, "record", "activate", record_id, "--idempotency-key", "fixture-activate")
    common = {"cwd": scope, "session_id": "upgrade-fixture", "turn_id": "turn-one"}
    call(old, cwd, "user-prompt-submit", request={**common, "hook_event_name": "UserPromptSubmit",
        "prompt": "Retain public Alpha evidence through the upgrade. 保留证据。"})
    call(old, cwd, "pre-compact", request={**common, "hook_event_name": "PreCompact", "trigger": "manual"})
    call(new, cwd, "post-compact", request={**common, "hook_event_name": "PostCompact", "trigger": "manual"})
    call(new, cwd, "session-start", request={"cwd": scope, "session_id": common["session_id"],
        "hook_event_name": "SessionStart", "source": "compact"})
    call(old, cwd, "retrieval", "rebuild")
    checks = [
        ("record", "show", record_id),
        ("record", "list", *scope_args, "--limit", "10"),
        ("ledger", "verify"),
        ("memory", "evidence", "--session-id", common["session_id"], "--turn-id", common["turn_id"]),
    ]
    observed = []
    for command in checks:
        previous, candidate = call(old, cwd, *command), call(new, cwd, *command)
        assert previous == candidate, command
        observed.append(" ".join(command[:2]))
    query = ("retrieval", "query", "--session-id", common["session_id"], "--turn-id", common["turn_id"],
             "--context-id", "fixture-after-compact", "--query", "SQLite", "--explain")
    old_query, new_query = (json.loads(call(exe, cwd, *query)) for exe in (old, new))
    assert record_id in json.dumps(old_query) and record_id in json.dumps(new_query)

    runtime = cwd / ".codex-memory"
    canonical_db = runtime / "db" / "memory.sqlite3"
    before = source_hash(canonical_db)
    manifests = {str(path.relative_to(runtime)): source_hash(path)
                 for path in (runtime / "checkpoints").rglob("*.json")}
    assert manifests
    with CognitiveStore(cwd) as store:
        audit = Compiler(store).compile(TaskSpec("compat", "Review SQLite storage", ("preserve ledger",),
                                                "fixture", {"platform": sys.platform}), "after-upgrade", 1)
        assert audit["status"] == "READY"
        capsule = store.get(audit["capsule_ref"], "capsule")
        assert any(item["legacy_id"] == record_id for item in capsule["legacy_context"])
    assert source_hash(canonical_db) == before
    assert all(source_hash(runtime / name) == expected for name, expected in manifests.items())
    assert call(old, cwd, *checks[0]) == call(new, cwd, *checks[0])
    return {"record_id": record_id, "same_wire_commands": observed,
            "retrieval_record_preserved": True, "canonical_sha256": before,
            "checkpoint_hashes": manifests, "synthetic_old_precompact_new_postcompact": True}


_HISTORICAL_SOURCE = r"""
import json
from pathlib import Path
import sys
sys.path.insert(0, sys.argv[1])
from codex_memory.cognitive.store import CognitiveStore
from codex_memory.cognitive.knowledge import Knowledge
with CognitiveStore(Path(sys.argv[2]), clock=lambda:10.0) as store:
    proof = store.evidence("已观察的旧失败".encode(), source_type="tool_execution",
                           source_ref="offline-fixture:original-check")
    knowledge = Knowledge(store)
    claim = knowledge.claim("prior local check", "synthetic")
    failure = knowledge.failure("original mismatch", "synthetic", (proof,),
                                reason="unknown", revisit_when="fixture changes")
    print(json.dumps({"proof":proof,"claim":claim,"failure":failure,
                      "claim_payload":store.get(claim),"failure_payload":store.get(failure)}))
"""

_HISTORICAL_READ = r"""
import json
from pathlib import Path
import sys
sys.path.insert(0, sys.argv[1])
from codex_memory.cognitive.store import CognitiveStore
with CognitiveStore(Path(sys.argv[2])) as store:
    assert store.evidence_bytes(sys.argv[3]) == "已观察的旧失败".encode()
    assert store.get(sys.argv[4])["statement"] == "prior local check"
"""


def historical_roundtrip(source: Path, path: Path) -> dict:
    repo(path)
    out = subprocess.run([sys.executable, "-I", "-B", "-c", _HISTORICAL_SOURCE, str(source), str(path)],
                         capture_output=True, check=True, timeout=45)
    original = json.loads(out.stdout)
    with CognitiveStore(path) as store:
        assert store.evidence_bytes(original["proof"]) == "已观察的旧失败".encode()
        assert store.get(original["claim"]) == original["claim_payload"]
        assert store.get(original["failure"]) == original["failure_payload"]
        assert store.get(original["proof"])["source_ref"] == "offline-fixture:original-check"
        spec = TaskSpec("compat", "verify old", ("preserve proof",), "synthetic", {"platform": sys.platform})
        Continuity(Knowledge(store)).save(spec, previous=None)
        assert store.connection.execute("SELECT value FROM meta WHERE key='version'").fetchone()[0] == "1"
    subprocess.run([sys.executable, "-I", "-B", "-c", _HISTORICAL_READ, str(source), str(path),
        original["proof"], original["claim"]], capture_output=True, check=True, timeout=45)
    return {"store_schema": 1, "source_sha256": source_hash(source / "codex_memory/cognitive/store.py"),
            "evidence_ref": original["proof"], "failure_ref": original["failure"], "old_reader_reopened": True}


_CRASH = r"""
import os
from pathlib import Path
import sys
from codex_memory.cognitive.store import CognitiveStore
with CognitiveStore(Path(sys.argv[1])) as store:
    with store.transaction():
        inserted = store.put("claim", {"scope":"fixture","statement":"uncommitted transaction"})
        store.event("injected_fault", inserted, {"phase":"before_commit"})
        os._exit(37)
"""


def process_fault(path: Path) -> dict:
    repo(path)
    spec = TaskSpec("resume", "Continue local check", ("keep pending action",),
                    "fixture", {"platform": sys.platform}, state={"pending": ["inspect result"]})
    with CognitiveStore(path) as store:
        checkpoint = Continuity(Knowledge(store)).save(spec, previous=None)
    interrupted = subprocess.run([sys.executable, "-I", "-B", "-c", _CRASH, str(path)],
                                 capture_output=True, timeout=45)
    assert interrupted.returncode == 37
    with CognitiveStore(path) as store:
        assert not store.objects("claim")
        assert [row[0] for row in store.connection.execute("SELECT kind FROM history")] == ["checkpoint"]
        assert Continuity(Knowledge(store)).latest("resume", "fixture")[0] == checkpoint
        assert store.connection.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    return {"exit": interrupted.returncode, "half_write_survived": False,
            "checkpoint_survived": True, "sqlite_integrity": "ok"}


def retained_failures(weak_path: Path, unknown_path: Path, path: Path) -> dict:
    repo(path)
    original = json.loads(weak_path.read_bytes())
    for arm in ("A", "B"):
        assert original[arm]["match"][0]["name"] == "agent-reach"
        overlap = original[arm]["match"][0]["overlap"]
        assert overlap == ["更新"] and not matching_terms(overlap, " ".join(overlap))

    raw = unknown_path.read_bytes()
    prior = json.loads(raw)
    assert prior["decision"] == prior["afterRestart"] == "UNKNOWN"
    assert prior["physicalSends"] == 0 and prior["unknownRetainsOriginalBinding"] == "h3"
    scope = "retained-failure-fixture"
    environment = {"host": "w2"}
    with CognitiveStore(path) as store:
        observed = store.evidence(raw, source_type="tool_execution", source_ref=str(unknown_path),
            scope=scope, operation_id=prior["operation"], outcome="unknown")
        item = {"id": prior["operation"], "summary": "Query the existing H3 operation", "evidence_ref": observed}
        spec = TaskSpec(prior["task"], "Resume the original H3 operation", ("preserve unknown state",),
                        scope, environment, state={"unknown_operations": [item]})
        Continuity(Knowledge(store)).save(spec, previous=None)
    with CognitiveStore(path) as store:
        audience = Audience(prior["task"], "replay-recipient", "reopened", prior["generation"] + 1)
        result = Compiler(store).resume(prior["task"], scope, environment, audience)
        assert result["status"] == "READY"
        assert json.loads(result["context"])["current_state"]["unknown_operations"] == [item]
        assert store.evidence_bytes(observed) == raw
    return {"weak_match_arms_suppressed": ["A", "B"], "weak_source_sha256": source_hash(weak_path),
            "unknown_source_sha256": source_hash(unknown_path), "original_operation": prior["operation"],
            "original_receipt_preserved": True, "original_status_preserved": "UNKNOWN"}


def measure(path: Path) -> dict:
    repo(path)
    scope = "performance-fixture"
    elapsed, digests = [], set()
    repeats = 30
    with CognitiveStore(path) as store:
        knowledge = Knowledge(store)
        proof = store.evidence(b"observed fixture check", source_type="tool_execution",
                               source_ref="performance:observed", scope=scope)
        with store.transaction():
            for number in range(250):
                phrase = "Node package entry" if number == 0 else f"Archived fixture topic {number}"
                knowledge.claim(phrase, scope, series=f"method-{number}", evidence_refs=(proof,),
                    method={"terms": [phrase], "steps": ["Resolve the current package's configured input file.",
                                                        "Inspect the runtime export."]})
        spec = TaskSpec("performance", "Inspect Node package entry", ("record evidence",), scope,
                        {"platform": sys.platform})
        compiler = Compiler(store)
        for _ in range(repeats):
            start = perf_counter()
            result = compiler.compile(spec, "repeat", 2)
            elapsed.append((perf_counter()-start)*1000)
            assert result["status"] == "READY"
            assert len(json.loads(result["context"])["optional_context"]) == 1
            digests.add(sha256(result["context"].encode()).hexdigest())
        assert len(digests) == 1
        return {"method_records": 250, "repeats": repeats, "first_ms": round(elapsed[0], 3),
                "median_ms": round(statistics.median(elapsed), 3),
                "p95_ms": round(statistics.quantiles(elapsed, n=20, method="inclusive")[18], 3),
                "max_ms": round(max(elapsed), 3), "stable_context_sha256": digests.pop(),
                "context_bytes": result["context_bytes"], "mandatory_bytes": result["mandatory_bytes"],
                "omitted_irrelevant_methods": 249, "model_calls": 0, "provider_billing": None}


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--public-entry", type=Path, required=True)
    parser.add_argument("--candidate-entry", type=Path, required=True)
    parser.add_argument("--historical-source", type=Path, action="append", required=True)
    parser.add_argument("--weak-match-case", type=Path, required=True)
    parser.add_argument("--unknown-case", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assert "site-packages" in Path(sys.modules["codex_memory"].__file__).parts
    root = args.output.resolve()
    root.mkdir()
    result = {"status": "PASS", "python": sys.version.split()[0], "platform": sys.platform,
              "public_roundtrip": public_roundtrip(args.public_entry.resolve(), args.candidate_entry.resolve(),
                                                    root / "public-project"),
              "historical_roundtrips": [historical_roundtrip(source.resolve(), root / f"historical-{number}")
                                        for number, source in enumerate(args.historical_source)],
              "process_fault": process_fault(root / "fault-project"),
              "retained_failures": retained_failures(args.weak_match_case.resolve(), args.unknown_case.resolve(),
                                                     root / "retained-failures"),
              "local_performance": measure(root / "performance-project")}
    rendered = json.dumps(result, ensure_ascii=True, indent=2) + "\n"
    (root / "verification.json").write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
