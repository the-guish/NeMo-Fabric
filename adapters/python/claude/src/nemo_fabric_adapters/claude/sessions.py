# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Keep Claude Code conversations in NeMo Fabric's retained agent storage.

Claude Code writes each conversation to ``<id>.jsonl``, with a ``<id>/`` folder
for subagent transcripts and stored tool results, under
``$CLAUDE_CONFIG_DIR/projects/<project key of the working folder>/``. The
adapter keeps a copy of both in ``RuntimeContext.state_dir`` and restores them
into the project folder of the current working folder before resuming, so a
conversation can continue from another working folder. ``CLAUDE_CONFIG_DIR``
is never moved: Claude Code keeps reading its credentials from where they are.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

from claude_agent_sdk import ClaudeAgentOptions
from claude_agent_sdk import project_key_for_directory
from nemo_fabric_adapter_contract.models import RuntimeContext
from nemo_fabric_adapters.common.lifecycle import LifecycleError
from nemo_fabric_adapters.common.local_interfaces import write_private_file

ADAPTER_ID = "nvidia.fabric.claude"
# Anthropic stop reasons that end a turn with a final assistant response.
_FINAL_STOP_REASONS = {"end_turn", "stop_sequence"}


@dataclass
class NativeSession:
    """One NeMo Fabric-selected Claude Code conversation."""

    session_id: str = field(repr=False)
    project_dir: Path = field(repr=False)
    projects_dir: Path = field(repr=False)
    store: Path = field(repr=False)
    marker: Path = field(repr=False)
    resume: bool = False
    warnings: list[dict[str, Any]] = field(default_factory=list)
    recovery_required: bool = False

    def start_output(self) -> dict[str, Any]:
        return {"session_id": self.session_id, "recovery_warnings": self.warnings}

    def apply(self, options: ClaudeAgentOptions) -> None:
        """Select this conversation, keeping its identity on resume."""
        options.continue_conversation = False
        # A forked resume would continue under a new identity.
        options.fork_session = False
        if self.resume:
            options.resume = self.session_id
            options.session_id = None
        else:
            # Claude Code accepts a caller-chosen UUID for a new conversation,
            # so the identity is known before the first turn.
            options.resume = None
            options.session_id = self.session_id

    def begin_turn(self, context: RuntimeContext) -> None:
        entries = _read_entries(self._live_transcript())
        marker: dict[str, Any] = {
            "state": "running",
            "invocation_id": context.invocation_id,
            "request_id": context.request_id,
        }
        if last := _last_uuid(entries):
            marker["last_uuid"] = last
        self._write_marker(marker)

    def finish_turn(self, completed: bool) -> None:
        """Retain the transcript; a turn without a terminal result stays uncertain."""
        self.save()
        if completed:
            self._write_marker({"state": "complete"})
        self.recovery_required = not completed

    def save(self) -> None:
        """Copy the live transcript and its session folder into retained storage."""
        source = self._live_transcript()
        if source is None:
            return
        try:
            _private_directory(self.store)
            _copy_file(source, self.store / source.name)
            folder = source.with_suffix("")
            if folder.is_dir() and not folder.is_symlink():
                shutil.copytree(
                    folder, self.store / folder.name, symlinks=True, dirs_exist_ok=True
                )
        except OSError as error:
            raise LifecycleError(
                "claude_session_save_failed",
                "Claude session could not be copied to retained storage",
            ) from error

    def _live_transcript(self) -> Path | None:
        name = f"{self.session_id}.jsonl"
        current = self.project_dir / name
        if _regular_file(current):
            return current
        # Claude Code chose another project folder; the identity is unique.
        found = [
            path for path in self.projects_dir.glob(f"*/{name}") if _regular_file(path)
        ]
        return max(found, key=lambda path: path.stat().st_mtime, default=None)

    def _write_marker(self, value: dict[str, Any]) -> None:
        if self.marker.parent.is_symlink():
            raise LifecycleError(
                "session_incompatible", "Session completion directory is invalid"
            )
        write_private_file(self.marker, json.dumps(value))


def open_session(
    context: RuntimeContext, cwd: Path, environment: dict[str, str]
) -> NativeSession | None:
    """Start or restore the selected conversation when Fabric retains state."""
    reference = context.session_ref
    if not context.state_dir:
        if reference is not None:
            raise LifecycleError(
                "session_storage_required", "Durable sessions require retained storage"
            )
        return None
    if reference is not None:
        if reference.adapter_id != ADAPTER_ID:
            raise LifecycleError(
                "session_adapter_mismatch", "Session reference targets another adapter"
            )
        session_id = reference.session_id
        if not _is_uuid(session_id):
            raise LifecycleError(
                "session_not_found", "Native session was not found in retained storage"
            )
    else:
        session_id = str(uuid4())

    state = Path(context.state_dir)
    projects = _projects_dir(environment)
    digest = hashlib.sha256(session_id.encode()).hexdigest()
    session = NativeSession(
        session_id=session_id,
        project_dir=projects / project_key_for_directory(cwd),
        projects_dir=projects,
        store=state / "sessions",
        marker=state / ".fabric-turns" / f"{digest}.json",
    )
    if reference is None:
        # Record the conversation, which has no transcript before its first turn.
        session._write_marker({"state": "complete"})
        return session

    marker = _read_marker(session.marker)
    try:
        source = _restore_source(session)
        if source is not None:
            _restore(source, session.project_dir)
    except OSError as error:
        raise LifecycleError(
            "session_incompatible", "Native session could not be restored"
        ) from error
    if source is None:
        if not marker:
            raise LifecycleError(
                "session_not_found", "Native session was not found in retained storage"
            )
        # The conversation never retained a turn: start it under its identity.
        entries: list[dict[str, Any]] = []
    else:
        session.resume = True
        entries = _read_entries(session.project_dir / source.name)

    interrupted = marker.get("state") == "running"
    session.recovery_required = interrupted and not _completed_after(
        entries, marker.get("last_uuid")
    )
    if session.recovery_required:
        session.warnings = [
            {
                "stage": "start",
                "code": "session_recovery_required",
                "message": (
                    "Session restored. Earlier turn completion is uncertain. "
                    "Inspect native and external state before explicitly continuing. "
                    "The restored history retains unfinished requests. The model may "
                    "act on unfinished requests after acknowledgment."
                ),
                "retryable": False,
                "metadata": {
                    **{
                        name: marker[name]
                        for name in ("invocation_id", "request_id")
                        if name in marker
                    },
                    "pending_tool_call_ids": _pending_tool_calls(entries),
                    "external_effects": "unknown",
                },
            }
        ]
    return session


def _is_uuid(value: str) -> bool:
    try:
        return str(UUID(value)) == value
    except ValueError:
        return False


def _projects_dir(environment: dict[str, str]) -> Path:
    """Return the projects folder Claude Code uses with this child environment."""
    if config := environment.get("CLAUDE_CONFIG_DIR"):
        return Path(config) / "projects"
    home = environment.get("HOME")
    return (Path(home) if home else Path.home()) / ".claude" / "projects"


def _regular_file(path: Path) -> bool:
    try:
        return stat.S_ISREG(path.lstat().st_mode)
    except OSError:
        return False


def _private_directory(path: Path) -> None:
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    if path.is_symlink() or not path.is_dir():
        raise LifecycleError(
            "session_incompatible", "Session storage directory is invalid"
        )


def _copy_file(source: Path, destination: Path) -> None:
    """Replace ``destination`` with a complete owner-only copy of ``source``."""
    descriptor, temporary = tempfile.mkstemp(
        dir=destination.parent, prefix=f".{destination.name}."
    )
    try:
        with os.fdopen(descriptor, "wb") as output, source.open("rb") as stream:
            shutil.copyfileobj(stream, output)
            output.flush()
            os.fsync(output.fileno())
        os.chmod(temporary, 0o600)
        os.replace(temporary, destination)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def _restore_source(session: NativeSession) -> Path | None:
    """Return the retained transcript, or a live copy that extends it.

    A live copy is newer only when the retained one is a prefix of it, as after
    a turn whose runtime ended before the adapter copied the transcript.
    """
    name = f"{session.session_id}.jsonl"
    retained = session.store / name
    if session.store.is_symlink():
        raise LifecycleError(
            "session_incompatible", "Session storage directory is invalid"
        )
    best = retained if _regular_file(retained) else None
    prefix = retained.read_bytes() if best is not None else b""
    best_size = len(prefix) if best is not None else -1
    for live in session.projects_dir.glob(f"*/{name}"):
        if not _regular_file(live) or (size := live.stat().st_size) <= best_size:
            continue
        with live.open("rb") as stream:
            if stream.read(len(prefix)) == prefix:
                best, best_size = live, size
    return best


def _restore(source: Path, project_dir: Path) -> None:
    project_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    destination = project_dir / source.name
    if source != destination:
        _copy_file(source, destination)
    folder = source.with_suffix("")
    if (
        folder != destination.with_suffix("")
        and folder.is_dir()
        and not folder.is_symlink()
    ):
        shutil.copytree(
            folder, destination.with_suffix(""), symlinks=True, dirs_exist_ok=True
        )


def _read_entries(path: Path | None) -> list[dict[str, Any]]:
    if path is None:
        return []
    entries = []
    try:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                try:
                    entry = json.loads(line)
                except ValueError:
                    # An interrupted write can leave a partial last line.
                    continue
                if isinstance(entry, dict):
                    entries.append(entry)
    except FileNotFoundError:
        return []
    except (OSError, UnicodeDecodeError) as error:
        raise LifecycleError(
            "session_incompatible", "Native session transcript is unreadable"
        ) from error
    return entries


def _last_uuid(entries: list[dict[str, Any]]) -> str | None:
    for entry in reversed(entries):
        if isinstance(entry.get("uuid"), str):
            return entry["uuid"]
    return None


def _main_chain(entries: list[dict[str, Any]]) -> list[tuple[int, dict[str, Any]]]:
    return [
        (index, entry)
        for index, entry in enumerate(entries)
        if entry.get("type") in {"user", "assistant"}
        and not entry.get("isSidechain")
        and isinstance(entry.get("message"), dict)
    ]


def _content(entry: dict[str, Any]) -> list[Any]:
    content = entry["message"].get("content")
    return content if isinstance(content, list) else []


def _completed_after(entries: list[dict[str, Any]], last_uuid: Any) -> bool:
    """Whether a final assistant response follows the turn marker's boundary.

    Claude Code persists the final response even when Fabric stopped before it
    recorded the turn as complete.
    """
    boundary = -1
    if isinstance(last_uuid, str):
        boundary = next(
            (
                index
                for index, entry in enumerate(entries)
                if entry.get("uuid") == last_uuid
            ),
            None,
        )
        if boundary is None:
            return False
    chain = _main_chain(entries)
    if not chain:
        return False
    index, entry = chain[-1]
    return (
        index > boundary
        and entry["type"] == "assistant"
        and entry["message"].get("stop_reason") in _FINAL_STOP_REASONS
        and not any(
            isinstance(block, dict) and block.get("type") == "tool_use"
            for block in _content(entry)
        )
    )


def _pending_tool_calls(entries: list[dict[str, Any]]) -> list[str]:
    pending: set[str] = set()
    for _index, entry in _main_chain(entries):
        for block in _content(entry):
            if not isinstance(block, dict):
                continue
            if block.get("type") == "tool_use" and isinstance(block.get("id"), str):
                pending.add(block["id"])
            elif block.get("type") == "tool_result":
                pending.discard(block.get("tool_use_id"))
    return sorted(pending)


def _read_marker(path: Path) -> dict[str, Any]:
    try:
        if path.parent.is_symlink():
            raise ValueError("invalid directory")
        flags = (
            os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        )
        try:
            expected = path.lstat()
        except FileNotFoundError:
            return {}
        if not stat.S_ISREG(expected.st_mode):
            raise ValueError("invalid file")
        descriptor = os.open(path, flags)
        with os.fdopen(descriptor, "r") as source:
            actual = os.fstat(source.fileno())
            if not stat.S_ISREG(actual.st_mode) or not os.path.samestat(
                expected, actual
            ):
                raise ValueError("invalid file")
            marker = json.loads(source.read(1024 * 1024))
        if (
            not isinstance(marker, dict)
            or marker.get("state") not in {"running", "complete"}
            or any(
                not isinstance(marker[name], str)
                for name in ("invocation_id", "request_id", "last_uuid")
                if name in marker
            )
        ):
            raise ValueError("invalid turn marker")
        return marker
    except (OSError, ValueError) as error:
        raise LifecycleError(
            "session_incompatible", "Session completion record is unreadable"
        ) from error
