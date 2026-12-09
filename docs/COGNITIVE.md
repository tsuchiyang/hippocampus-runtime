# Cognitive Runtime

The cognitive interface is opt-in. The existing hook commands and canonical
memory ledger retain their public API. The installed entry point accepts
`codex-memory-hook cognitive OPERATION` with one UTF-8 JSON object on stdin.

```json
{
  "cwd": "/path/to/a/git/project",
  "scope": "current-project",
  "payload": {}
}
```

Use the absolute path of a disposable Git project when trying examples. The
entry point is intended for a trusted local operator or host process. The host
supplies the current task, scope, access decisions, observations and context
generation. An embedded host can call `codex_memory.cognitive.cli.dispatch` with
an authorization callback accepting a record ID and its stored scope. The
callback must make the decision for the current reader. The project owner
already has filesystem access when using the standalone CLI.

## Evidence and applicability

| Operation | Relevant payload fields |
| --- | --- |
| `evidence` | `text` or `base64`, `source_type`, `source_ref`, optional `producer` and stable `occurrence_id`. Additional fields describe trusted host observations. |
| `claim` | `statement`, `evidence_refs`, optional `dependencies`, `conditions`, `environment_keys`, `series`, `predecessor`, and time-sensitive review settings. |
| `verification` | `claim`, `environment`, `method`, `result`, `evidence_refs`, and optional `failure_is_refutation`. The tool evidence binds the claim ID in `verification_subject`, the exact `check_result` and the canonical full `environment_fingerprint`. |
| `review-due` / `assess` | `claim` and `environment`. Review also takes a `reason`, optional `stale`, and evidence. |
| `constraint` / `replace-constraint` | `statement` and exact `evidence` from an explicit user instruction. Replacement also takes `old`. |
| `failure` | `observed`, `evidence_refs`, `reason`, `revisit_when`, optional `goal`, `action`, `cause`, `conditions`, `environment`, `terms`, `alternatives`, and verification references. |

The store preserves exact evidence bytes and origin. Supply a stable occurrence
ID when retrying the same host event. Reuse with changed bytes or metadata is
refused. Evidence classifications are assertions by the authenticated caller.
A verified result has a scoped check and proof. Select environment keys that
actually affect the claim, such as an entry digest or tool version. Existing
claims without a projection use the full environment. Verification at an old
fingerprint stays inspectable when a new fingerprint requires a check.

Only explicitly sourced user instructions can become cognitive constraints.
Derived facts, methods and failures travel as quoted context. A recorded
failure can be useful with an unknown cause. It is selected using declared
task-specific terms and conditions, and carries the original evidence and a
condition for revisiting it.

## Learning and exact reads

Have the host call `closeout` when its enabled learning callback has a finalized
outcome. Supply `enabled`, `task_id`, `closeout_id`, `outcome`,
`environment`, and `evidence_refs`. An observed tool receipt carries
`task_id` and `task_outcome`. Supply an optional `method` from the existing
distiller, `failure` from the observed failure, `applied` from actual use, or
`check_ref` from successful verification of the same task and environment.

A method includes a stable `series`, `problem`, task-specific `terms`,
`steps` and `checks`. It can include `parameters`, `limitations`, applicability
`conditions` and `environment_keys`. Keep workspace-specific values in
`instance` and use the project’s scope. A changed method may name
`predecessor`. An identical method reuses its immutable revision and appends
the new observation. Concurrent applicable successors are retained and require
review before direct use. Saving an unverified candidate is supported after one
observed task. An `applied` mapping uses a revision as its key and an observed
tool evidence ID as its value. The evidence binds both `task_id` and `applied_ref`.

The compiler offers a small catalog. Use `describe` with `ref` for a fixed
reference and byte digest and `read` with `ref`, `sha256_expected` and optional
`start` and `end` for a half-open byte range. The answer includes Base64 for
exact bytes and a digest of the fragment. Evidence hashes cover original bytes.
Method hashes cover the canonical JSON body and are separate from the content
ID, which also identifies the revision and its source binding.

A read or successful serialization is preparation. Use `confirm-delivery`
after the host observes the actual context input. Its payload includes the
audience, fixed reference, digest, optional byte range and an `evidence_ref`.
The tool receipt metadata `delivered_content` binds this audience's digest,
reference, full digest, range and fragment digest. Full delivery is recognized
only for that task, Agent, window and context generation. Compaction or replacement
of the visible context advances the host's generation. Explicit authorized
reads remain available in every generation.

## Continuation

Supply a `TaskSpec` to `compile` with `attempt_id`, `generation`, and optional
`audience`. Its fields include `task_id`, `scope`, `goal`,
`acceptance_criteria`, `environment`, and optionally required, optional,
premise and hypothesis references, context budgets, and task state. Use
`state.search_terms` for additional task-specific search phrases. Required
premises are checked for current applicability. Hypotheses retain their label.
Budget limits are UTF-8 bytes for the rendered Runtime context. Existing
`TaskSpec` budget field names are preserved. The host checks its model's final
request including instructions, tool definitions and prior context.

Use `checkpoint` with the complete `spec` and the last checkpoint as
`previous`. Use null for the first revision. Task state can include `pending`,
`in_progress`, `hypotheses`, `next_steps` and exact method IDs in `pinned`.
A `completed`, `unknown_operations` or `resolved_operations` item contains
`id`, `summary` and `evidence_ref`. Its observed host receipt binds
`operation_id` and `outcome`. Unknown operations retain their original identity
until confirmed or failed by the host. The Runtime never runs those operations.

Use `resume` with `task_id`, the current `environment`, and an `audience`
object with `task_id`, `agent_id`, `window_id` and `generation`.
Optional `limits` override the original context budgets. A `READY` response
includes the exact context, capsule reference and inclusion audit. A
`BLOCKED` response is a successful protocol exchange with missing required
items identified in `gaps` and no executable context. Inspect `status` before
continuing. A host-finished checkpoint with a terminal receipt returns
`FINISHED` on resume.

A typical flow uses a package manifest read, an entry-file read and a local
test receipt for closeout. A later task can select the learned method, fetch
its fixed body, use the current entry, and run the current test. When the
entry changes, the pinned version remains readable and current adoption
requires revalidation. A new window resumes with the prior observations,
current constraints and unresolved IDs. A peer retrieves allowed content
through its host's existing exchange policy.

## Storage and recovery

Cognitive history lives in `.codex-memory/cognitive/runtime.sqlite3` and uses
the existing content-addressed blob directory. The canonical public ledger
and checkpoints keep their original format. Schema 1 stores from the
historical Cognitive Runtime retain their objects and IDs. The new compiler
emits schema 3 capsules. Historical capsule bytes can still be inspected in
the store. Old experimental Worker execution is outside this interface.

For a backup, stop writers and copy the entire `.codex-memory` directory,
including blobs and SQLite sidecars if present. Keep the original project
identity. Restore the copy into an isolated project before replacing a live
directory. This interface preserves append-only evidence. A record-level purge
covering both stores and shared blobs requires a separately verified retention
workflow. Scope rules and revocation apply on each new read.
