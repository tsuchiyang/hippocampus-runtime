"""Worker request validation shared with the existing Hippo Harness bridge."""
from __future__ import annotations

import hashlib
import os

from .contracts import CognitiveError, canonical

_POWERSHELL = (
    "Local PowerShell execution notes (transport guidance)\n"
    "Use the existing shell. Prefer apply_patch to edit UTF-8 files. Read back the intended edit. "
    "Avoid piping Python text, here-strings and Add-Content edits: Windows PowerShell can silently replace Unicode "
    "or append after return. Avoid hand-encoding long Base64 programs. The helper write command is a fallback; "
    "for solution.py use --entry normalize so a replacement must still define the entry function.\n"
    "Use one command per tool call, inspect the exit code and JSON, fix errors before proceeding. "
    "Run python .hippocampus-exec.py check FILE.py for syntax and unreachable code. For normalize tasks add "
    "--entry normalize --expected-keys followed by all current output keys separated by spaces. "
    "When supplied, also pass --inputs .hippocampus-public-inputs.json to exercise the shared public inputs. "
    "Those checks cover general behavior and do not certify hidden expected values. "
    "You may create, repair, update or delete your own scratch self-check files such as checks.py to follow "
    "the current public requirements. Host-owned independent acceptance checks and requirements are protected. "
    "Run additional self-checks from a UTF-8 file: python .hippocampus-exec.py run checks.py.\n"
    "For normalize tasks with the shared inputs, explicitly finish and submit using "
    "python .hippocampus-exec.py finish --source solution.py --entry normalize --expected-keys CURRENT_KEYS "
    "--inputs .hippocampus-public-inputs.json --task-id TASK --attempt-id ATTEMPT --claim 'YOUR CLAIM' "
    "--changed-paths solution.py. This checks the public inputs and writes your report only on success. "
    "For other tasks write a current report with python .hippocampus-exec.py report --task-id TASK "
    "--attempt-id ATTEMPT --claim 'YOUR CLAIM' --changed-paths FILE. "
    "Replace placeholders using the current request. Past commands and scratch assertions require rechecking "
    "against current identities, files and requirements. "
    "The helper is workspace tooling; list only task artifacts in changed paths."
)

_VIEW_PLACEHOLDER = "worker_view-" + "0" * 64
_REQUEST_FIELDS = {"schema_version", "task_id", "attempt_id", "execution_generation",
                   "view_ref", "context", "context_digest", "input_limit_bytes"}


def _request(capsule: dict, view: dict, available: int) -> dict:
    context = view["context"]
    return {"schema_version": "2", "task_id": capsule["task_id"], "attempt_id": capsule["attempt_id"],
        "execution_generation": capsule["execution_generation"],
        "view_ref": capsule.get("worker_view_ref") or _VIEW_PLACEHOLDER, "context": context,
        "context_digest": hashlib.sha256(context.encode("utf-8")).hexdigest(),
        "input_limit_bytes": max(0, available)}


def _herdr_text(request: dict, *, include_report_identity: bool = True, include_execution_guidance: bool = True) -> str:
    contract = (request["context"] + "\n\nWorkerResult transport contract\n"
        "Execute the task in the current workspace. Write worker-result.json with task_id, attempt_id, "
        "claim and changed_paths. Do not modify Runtime state or inherit prior transcripts. "
        "The Runtime independently verifies the result.")
    if include_report_identity:
        contract += ("\ntask_id: " + canonical(request["task_id"]) + "\nattempt_id: " + canonical(request["attempt_id"])
                     + "\nexecution_generation: " + str(request["execution_generation"]))
    if include_execution_guidance and os.name == "nt":
        contract += "\n\n" + _POWERSHELL
    return contract


def validate_worker_request(request: dict) -> None:
    if (not isinstance(request, dict) or set(request) != _REQUEST_FIELDS or request["schema_version"] != "2"
            or not isinstance(request["context"], str) or not request["context"]
            or any(not isinstance(request[key], str) or not request[key] for key in ("task_id", "attempt_id", "view_ref"))
            or type(request["execution_generation"]) is not int or request["execution_generation"] < 0
            or type(request["input_limit_bytes"]) is not int or request["input_limit_bytes"] <= 0):
        raise CognitiveError("invalid Worker request")
    if hashlib.sha256(request["context"].encode("utf-8")).hexdigest() != request["context_digest"]:
        raise CognitiveError("Worker context digest mismatch")
    if max(len(canonical(request).encode("utf-8")), len(_herdr_text(request).encode("utf-8"))) > request["input_limit_bytes"]:
        raise CognitiveError("Worker delivery exceeds its input budget")


def worker_request(capsule: dict, view: dict, *, available: int) -> dict:
    request = _request(capsule, view, available)
    validate_worker_request(request)
    return request
