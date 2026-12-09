"""Opt-in durable sidecar; existing canonical ledger versions remain unchanged."""
from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import time
from typing import Any, Callable, Iterator

from codex_memory.blob_store import BlobRef, BlobStore
from codex_memory.database import connect_database
from codex_memory.ledger_common import parse_json_value
from codex_memory.memory_security import reject_secrets, SecretRejected
from codex_memory.paths import RuntimePaths, ensure_safe_child_directory, require_safe_file
from .contracts import CognitiveError, canonical, digest, text


_SCHEMA = (
    "CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY,value TEXT NOT NULL)",
    """CREATE TABLE IF NOT EXISTS objects(
       id TEXT PRIMARY KEY,kind TEXT NOT NULL,payload TEXT NOT NULL,digest TEXT NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS history(
       seq INTEGER PRIMARY KEY AUTOINCREMENT,kind TEXT NOT NULL,subject TEXT NOT NULL,
       payload TEXT NOT NULL,created_at REAL NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS tasks(
       id TEXT PRIMARY KEY,spec TEXT NOT NULL,generation INTEGER NOT NULL DEFAULT 0,
       current_attempt TEXT,receipt TEXT)""",
    """CREATE TABLE IF NOT EXISTS attempts(
       id TEXT PRIMARY KEY,task_id TEXT NOT NULL REFERENCES tasks(id),
       generation INTEGER NOT NULL,state TEXT NOT NULL,expires REAL NOT NULL,
       base TEXT NOT NULL,capsule TEXT,submission TEXT,verification TEXT,cleanup TEXT)""",
    """CREATE TABLE IF NOT EXISTS receipts(
       task_id TEXT PRIMARY KEY REFERENCES tasks(id),key TEXT NOT NULL UNIQUE,
       result_digest TEXT NOT NULL,payload TEXT NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS native_attempt_seals(
       attempt_id TEXT PRIMARY KEY REFERENCES attempts(id), seal_ref TEXT NOT NULL)""",
    "CREATE TABLE IF NOT EXISTS project_head(singleton INTEGER PRIMARY KEY CHECK(singleton=1),manifest TEXT NOT NULL)",
    "CREATE INDEX IF NOT EXISTS cognitive_history_subject ON history(subject, seq)",
    "CREATE INDEX IF NOT EXISTS cognitive_objects_kind ON objects(kind)",
)

_NUMERIC_USAGE_KEYS = frozenset({
    "token_budget", "prefix_tokens", "tool_tokens", "measured_tokens_upper_estimate",
    "input_tokens", "cached_input_tokens", "output_tokens",
    "reserve_tokens", "fresh_host_tokens", "active_tokens", "last_response_context_tokens",
})


def privacy_view(value: Any) -> Any:
    """Do not mistake our typed numeric usage metadata for credential text."""
    if isinstance(value, dict):
        return {key: privacy_view(item) for key, item in value.items()
                if not (key in _NUMERIC_USAGE_KEYS and type(item) is int and item >= 0)}
    if isinstance(value, (list, tuple)):
        return [privacy_view(item) for item in value]
    return value


class CognitiveStore:
    """Trusted coordinator API. Workers submit results; they do not receive this handle."""

    def __init__(self, root: Path, *, clock: Callable[[], float] = time.time):
        self.paths = RuntimePaths.for_repo(root)
        self.paths.ensure()
        directory = self.paths.runtime_root / "cognitive"
        ensure_safe_child_directory(self.paths.runtime_root, directory)
        self.database_path = directory / "runtime.sqlite3"
        for suffix in ("", "-wal", "-shm", "-journal"):
            leaf = Path(str(self.database_path) + suffix)
            require_safe_file(leaf, directory, require_exists=False, allow_disappearance=bool(suffix))
            try:
                links = leaf.lstat().st_nlink
            except FileNotFoundError:
                continue
            if links != 1:
                raise CognitiveError("sidecar must not be hardlinked")
        self.connection = connect_database(self.database_path)
        self.blobs = BlobStore(self.paths.blobs_dir)
        self.clock = clock
        try:
            with self.transaction():
                for statement in _SCHEMA:
                    self.connection.execute(statement)
                version = self.connection.execute("SELECT value FROM meta WHERE key='version'").fetchone()
                if version is not None and version[0] != "1":
                    raise CognitiveError("unsupported cognitive schema")
                self.connection.execute("INSERT OR IGNORE INTO meta VALUES('version','1')")
                for table in ("objects", "history", "receipts"):
                    for action in ("UPDATE", "DELETE"):
                        self.connection.execute(
                            f"CREATE TRIGGER IF NOT EXISTS {table}_{action.lower()} "
                            f"BEFORE {action} ON {table} BEGIN SELECT RAISE(ABORT,'append-only'); END"
                        )
                manifest = self.put("manifest", {"files": {}})
                self.connection.execute("INSERT OR IGNORE INTO project_head VALUES(1,?)", (manifest,))
        except BaseException:
            self.connection.close()
            raise

    def close(self) -> None:
        self.connection.close()

    def __enter__(self) -> "CognitiveStore":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    @contextmanager
    def transaction(self) -> Iterator[None]:
        if self.connection.in_transaction:
            raise CognitiveError("nested control transactions are not allowed")
        self.connection.execute("BEGIN IMMEDIATE")
        try:
            yield
            self.connection.commit()
        except BaseException:
            self.connection.rollback()
            raise

    def put(self, kind: str, value: dict[str, Any]) -> str:
        text(kind, "object kind")
        if not isinstance(value, dict):
            raise CognitiveError("stored payload must be an object")
        try:
            reject_secrets(statement="", value=privacy_view(value))
        except SecretRejected as exc:
            raise CognitiveError("private content was rejected") from exc
        payload = canonical(value)
        checksum = digest({"kind": kind, "payload": value})
        identifier = f"{kind}-{checksum}"
        self.connection.execute(
            "INSERT OR IGNORE INTO objects VALUES(?,?,?,?)",
            (identifier, kind, payload, checksum),
        )
        self.get(identifier, kind)
        return identifier

    def get(self, identifier: str, kind: str | None = None) -> dict[str, Any]:
        row = self.connection.execute("SELECT * FROM objects WHERE id=?", (identifier,)).fetchone()
        if row is None or (kind is not None and row["kind"] != kind):
            raise CognitiveError("object not found or wrong type")
        try:
            payload = parse_json_value(row["payload"])
        except ValueError as exc:
            raise CognitiveError("object integrity failure") from exc
        if (canonical(payload) != row["payload"]
                or digest({"kind": row["kind"], "payload": payload}) != row["digest"]
                or identifier != f"{row['kind']}-{row['digest']}"):
            raise CognitiveError("object integrity failure")
        return payload

    def kind(self, identifier: str) -> str:
        row = self.connection.execute("SELECT kind FROM objects WHERE id=?", (identifier,)).fetchone()
        if row is None:
            raise CognitiveError("object not found")
        self.get(identifier)
        return row[0]

    def objects(self, kind: str) -> list[tuple[str, dict[str, Any]]]:
        return [(row[0], self.get(row[0], kind)) for row in self.connection.execute(
            "SELECT id FROM objects WHERE kind=? ORDER BY rowid", (kind,)).fetchall()]

    def event(self, kind: str, subject: str, payload: dict[str, Any]) -> None:
        reject_secrets(statement="", value=privacy_view(payload))
        self.connection.execute("INSERT INTO history(kind,subject,payload,created_at) VALUES(?,?,?,?)",
                                (kind, subject, canonical(payload), self.clock()))

    def events(self, subject: str) -> list[dict[str, Any]]:
        return [{"seq": row["seq"], "kind": row["kind"], "payload": json.loads(row["payload"]),
                 "created_at": row["created_at"]} for row in self.connection.execute(
                     "SELECT * FROM history WHERE subject=? ORDER BY seq", (subject,))]

    def evidence(self, data: bytes, *, source_type: str, source_ref: str,
                 producer: str = "operator", occurrence_id: str | None = None,
                 **metadata: Any) -> str:
        if source_type not in {"user_instruction", "tool_execution", "worker_report", "external_reference"}:
            raise CognitiveError("invalid evidence source")
        text(source_ref, "source_ref")
        text(producer, "producer")
        if not isinstance(data, bytes):
            raise CognitiveError("evidence must be bytes")
        if "scope" in metadata:
            text(metadata["scope"], "evidence scope")
        source = {"source_type": source_type, "source_ref": source_ref,
                  "producer": producer, "metadata": metadata}
        reject_secrets(statement=data.decode("utf-8", errors="replace"), value=source)
        if occurrence_id is None:
            return self._put_evidence(data, source)
        from hashlib import sha256
        subject = "evidence-capture:" + digest([metadata.get("scope"), producer,
                                                text(occurrence_id, "occurrence_id")])
        signature = digest([sha256(data).hexdigest(), source])
        with self.transaction():
            for event in self.events(subject):
                if event["kind"] != "evidence_capture":
                    continue
                latest = event["payload"]
                if latest["input_digest"] != signature:
                    raise CognitiveError("evidence occurrence already bound to different content")
                self.evidence_bytes(latest["ref"])
                return latest["ref"]
            ref = self._put_evidence(data, source)
            self.event("evidence_capture", subject, {"input_digest": signature, "ref": ref})
            return ref

    def _put_evidence(self, data: bytes, source: dict) -> str:
        blob = self.blobs.put_bytes(data)
        return self.put("evidence", {**source, "collected_at": self.clock(),
            "blob": {"sha256": blob.sha256, "byte_size": blob.byte_size, "relative_path": blob.relative_path}})

    def evidence_bytes(self, identifier: str) -> bytes:
        evidence = self.get(identifier, "evidence")
        return self.blobs.read(BlobRef(**evidence["blob"]))

    def head(self) -> str:
        return self.connection.execute("SELECT manifest FROM project_head WHERE singleton=1").fetchone()[0]

    def files(self, manifest: str | None = None) -> dict[str, dict[str, Any]]:
        return self.get(manifest or self.head(), "manifest")["files"]

    def read_artifact(self, path: str) -> bytes:
        from .contracts import artifact_path
        ref = self.files().get(artifact_path(path))
        if ref is None:
            raise CognitiveError("artifact does not exist")
        return self.blobs.read(BlobRef(**ref))
