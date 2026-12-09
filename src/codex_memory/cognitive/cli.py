"""Opt-in JSON commands for a trusted local operator or host."""
from __future__ import annotations

from base64 import b64decode, b64encode
import json
import sqlite3
from pathlib import Path

from codex_memory.blob_store import BlobIntegrityError
from codex_memory.ledger_common import parse_json_value
from codex_memory.paths import RuntimePathError

from .compiler import Compiler
from .contracts import CognitiveError, TaskSpec, text
from .learning import Learning
from .references import Audience
from .store import CognitiveStore


def dispatch(store: CognitiveStore, operation: str, scope: str, payload: dict, *, authorize=None) -> dict:
    """Host entry point. Scope and authorization come from the trusted caller."""
    text(scope, "scope")
    if not isinstance(payload, dict) or "scope" in payload:
        raise CognitiveError("invalid cognitive payload")
    compiler = Compiler(store, authorize=authorize)
    knowledge, references, continuity = compiler.knowledge, compiler.references, compiler.continuity
    fields = dict(payload)
    if operation == "evidence":
        given_text, raw = fields.pop("text", None), fields.pop("base64", None)
        if (given_text is None) == (raw is None):
            raise CognitiveError("exactly one evidence body is required")
        if given_text is not None and not isinstance(given_text, str):
            raise CognitiveError("text evidence must be UTF-8 text")
        data = given_text.encode("utf-8") if given_text is not None else b64decode(raw, validate=True)
        return {"ref": store.evidence(data, scope=scope, **fields)}
    if operation == "claim":
        return {"ref": knowledge.claim(scope=scope, **fields)}
    if operation == "constraint":
        return {"ref": knowledge.constraint(scope=scope, **fields)}
    if operation == "replace-constraint":
        knowledge.source(fields["old"], scope, "constraint")
        return {"ref": knowledge.supersede_constraint(**fields)}
    if operation == "failure":
        return {"ref": knowledge.failure(scope=scope, **fields)}
    if operation == "verification":
        return {"ref": knowledge.record_verification(scope=scope, **fields)}
    if operation == "review-due":
        knowledge.review_due(scope=scope, **fields)
        return {"status": "recorded"}
    if operation == "assess":
        return knowledge.assess(scope=scope, **fields)
    if operation == "closeout":
        return Learning(knowledge).closeout(scope=scope, **fields)
    if operation == "describe":
        return references.describe(scope=scope, **fields)
    if operation == "read":
        data, fragment = references.read(scope=scope, **fields)
        return {**fragment, "base64": b64encode(data).decode("ascii")}
    if operation == "confirm-delivery":
        audience = Audience(**fields.pop("audience"))
        references.confirm_delivery(scope=scope, audience=audience, **fields)
        return {"status": "recorded"}
    if operation == "resume":
        audience = Audience(**fields.pop("audience"))
        return compiler.resume(scope=scope, audience=audience, **fields)
    if operation in {"checkpoint", "compile"}:
        spec = TaskSpec.from_dict(fields.pop("spec"))
        if spec.scope != scope:
            raise CognitiveError("task scope does not match the authorized scope")
        if operation == "checkpoint":
            return {"ref": continuity.save(spec, **fields)}
        identity = fields.pop("audience", None)
        audience = Audience(**identity) if identity is not None else None
        return compiler.compile(spec, audience=audience, **fields)
    raise CognitiveError("unsupported cognitive command")


def run_command(operation: str, raw: str, resolve_root, stdout, stderr) -> int:
    try:
        request = parse_json_value(raw)
        if not isinstance(request, dict) or set(request) != {"cwd", "scope", "payload"}:
            raise CognitiveError("invalid cognitive envelope")
        root = resolve_root(Path(text(request["cwd"], "cwd")))
        with CognitiveStore(root) as store:
            response = dispatch(store, operation, request["scope"], request["payload"])
        stdout.write(json.dumps(response, ensure_ascii=True, separators=(",", ":"), allow_nan=False) + "\n")
        return 0
    except (ValueError, TypeError, KeyError, RuntimeError, OSError, sqlite3.Error,
            RuntimePathError, BlobIntegrityError, RecursionError):
        stderr.write("codex-memory-hook: cognitive request refused\n")
        return 2
