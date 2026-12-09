"""Executed checks. Terminal status and submitted prose are never verification."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import time

from .contracts import CognitiveError, text, number
from .store import CognitiveStore


def execute_check(store: CognitiveStore, *, subject_ref: str, environment: dict,
                  scope: str, argv: list[str] | tuple[str, ...], cwd: Path,
                  timeout: float = 30, snapshot_ref: str | None = None,
                  failure_is_refutation: bool = False, private_output: bool = False,
                  executable_sha256: str | None = None) -> str:
    command = tuple(text(arg, "verification argument") for arg in argv)
    if not command:
        raise CognitiveError("verification requires a command")
    number(timeout, "timeout", positive=True)
    if not cwd.is_dir():
        raise CognitiveError("verification directory is missing")
    if type(failure_is_refutation) is not bool:
        raise CognitiveError("refutation policy must be explicit boolean")
    started = time.monotonic()
    try:
        if executable_sha256 is not None:
            with Path(command[0]).open("rb") as binary:
                if hashlib.file_digest(binary, "sha256").hexdigest() != executable_sha256:
                    raise CognitiveError("bound verifier executable changed")
        completed = subprocess.run(command, cwd=cwd, capture_output=True, timeout=timeout,
                                   shell=False)
        output = {"returncode": completed.returncode}
        if private_output:
            output["private_output"] = {
                key: {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
                for key, raw in (("stdout", completed.stdout), ("stderr", completed.stderr))
            }
        else:
            output.update(stdout=completed.stdout.decode("utf-8", "replace"),
                          stderr=completed.stderr.decode("utf-8", "replace"))
        outcome = "pass" if completed.returncode == 0 else "fail"
    except subprocess.TimeoutExpired:
        output, outcome = {"error": "verification timeout"}, "inconclusive"
    except OSError:
        output, outcome = {"error": "verification command unavailable"}, "inconclusive"
    if sum(len(str(value)) for value in output.values()) > 512_000:
        output, outcome = {"error": "verification output limit exceeded"}, "inconclusive"
    evidence = store.evidence(
        json.dumps(output, ensure_ascii=False).encode("utf-8"),
        source_type="tool_execution", source_ref="coordinator:execute-check",
        producer="cognitive-verifier/v1", scope=scope, argv=None if private_output else list(command), cwd=str(cwd),
        environment=environment, snapshot_ref=snapshot_ref, elapsed_seconds=time.monotonic() - started,
    )
    return store.put("verification", {"subject_ref": subject_ref,
        "environment": environment, "scope": scope, "result": outcome,
        "evidence_refs": [evidence], "method": "exit-code/v1", "argv": None if private_output else list(command),
        "snapshot_ref": snapshot_ref, "performed_at": store.clock(),
        "failure_is_refutation": failure_is_refutation,
        "limitations": "The trusted operator chooses the command and acceptance contract."})
