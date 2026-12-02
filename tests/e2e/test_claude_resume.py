# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Durable Claude Code conversations across NeMo Fabric runtimes and workspaces."""

import json
import os
import shutil
import sys
from pathlib import Path
from uuid import uuid4

import pytest
import requests

from nemo_fabric import Fabric, FabricConfig, SessionRef
from nemo_fabric.errors import FabricRuntimeError

ROOT = Path(__file__).resolve().parents[2]
MOCK_CLAUDE_CLI = ROOT / "tests" / "fixtures" / "claude" / "mock-claude-cli.py"

pytestmark = pytest.mark.skipif(
    sys.platform == "win32",
    reason="the mock Claude CLI is not yet a Windows executable",
)


@pytest.fixture(name="claude_home", autouse=True)
def claude_home_fixture(restore_environ, tmp_path) -> Path:
    """Give Claude Code a private home and use the current interpreter."""
    restore_environ["ADAPTER_PYTHON"] = sys.executable
    home = tmp_path / "home"
    home.mkdir()
    restore_environ["HOME"] = str(home)
    restore_environ.pop("CLAUDE_CONFIG_DIR", None)
    restore_environ["CLAUDE_AGENT_SDK_SKIP_VERSION_CHECK"] = "1"
    return home


def resume_config(tmp_path: Path, workspace: str, **model) -> FabricConfig:
    path = tmp_path / workspace
    path.mkdir(exist_ok=True)
    env = {"CLAUDE_AGENT_SDK_SKIP_VERSION_CHECK": "1"}
    if not model:
        env |= {
            "FABRIC_TEST_CLAUDE_CLI_PATH": str(MOCK_CLAUDE_CLI),
            "MOCK_CLAUDE_CLI_LOG": str(tmp_path / "claude-args.jsonl"),
            "MOCK_CLAUDE_CLI_HISTORY_LOG": str(tmp_path / "claude-history.jsonl"),
        }
    return FabricConfig.from_mapping(
        {
            "metadata": {"name": "reviewer"},
            "harness": {
                "adapter_id": "nvidia.fabric.claude",
                "settings": {"setting_sources": [], "permission_mode": "dontAsk"},
            },
            "models": {
                "default": model
                or {"provider": "anthropic", "model": "claude-sonnet-4-5"}
            },
            "runtime": {"keep_state": True, "artifacts": str(tmp_path / "artifacts")},
            "environment": {"provider": "local", "workspace": str(path), "env": env},
        }
    )


def history(tmp_path: Path) -> list[str]:
    lines = (tmp_path / "claude-history.jsonl").read_text().splitlines()
    return json.loads(lines[-1])["prompts"]


async def test_fresh_runtime_confirms_session_and_resumes_in_another_workspace(
    tmp_path, claude_home
):
    fabric = Fabric()
    config = resume_config(tmp_path, "workspace-a")
    assert fabric.plan(config, base_dir=tmp_path).capabilities.session_resume is True
    async with await fabric.start_runtime(config, base_dir=tmp_path) as first:
        reference = first.session_ref
        assert isinstance(reference, SessionRef)
        assert reference.adapter_id == "nvidia.fabric.claude"
        result = await first.invoke(input="remember cedar-428")
        assert result.status == "succeeded"
        assert result.session_ref == reference
    saved = reference.to_mapping()
    # The follow-up runs in a pooled workspace of a replacement sandbox.
    shutil.rmtree(claude_home / ".claude")

    async with await fabric.start_runtime(
        resume_config(tmp_path, "workspace-b"),
        base_dir=tmp_path,
        session_ref=SessionRef.from_mapping(saved),
    ) as resumed:
        assert resumed.session_ref == reference
        assert resumed.recovery_warnings == ()
        result = await resumed.invoke(input="what did I ask?")
        assert result.status == "succeeded"
        assert result.session_ref == reference

    assert history(tmp_path) == ["remember cedar-428", "what did I ask?"]
    retained = (
        tmp_path
        / "artifacts/.fabric/state/nvidia.fabric.claude/reviewer/sessions"
        / f"{reference.session_id}.jsonl"
    )
    assert b"what did I ask?" in retained.read_bytes()


async def test_single_runs_continue_one_conversation(tmp_path):
    fabric = Fabric()
    first = await fabric.run(
        resume_config(tmp_path, "workspace-a"), base_dir=tmp_path, input="first task"
    )
    assert first.status == "succeeded"
    assert first.session_ref.adapter_id == "nvidia.fabric.claude"
    follow_up = await fabric.run(
        resume_config(tmp_path, "workspace-b"),
        base_dir=tmp_path,
        input="follow-up task",
        session_ref=first.session_ref,
    )
    assert follow_up.status == "succeeded"
    assert follow_up.session_ref == first.session_ref
    assert history(tmp_path) == ["first task", "follow-up task"]


async def test_retention_without_reference_starts_a_new_conversation(tmp_path):
    fabric = Fabric()
    config = resume_config(tmp_path, "workspace-a")
    async with await fabric.start_runtime(config, base_dir=tmp_path) as first:
        await first.invoke(input="first conversation")
    async with await fabric.start_runtime(config, base_dir=tmp_path) as second:
        assert second.session_ref != first.session_ref
        await second.invoke(input="second conversation")
    assert history(tmp_path) == ["second conversation"]


@pytest.mark.parametrize(
    "adapter_id,code",
    [
        ("nvidia.fabric.hermes", "session_adapter_mismatch"),
        ("nvidia.fabric.claude", "session_not_found"),
    ],
)
async def test_unusable_reference_is_rejected_before_claude_starts(
    tmp_path, adapter_id, code
):
    reference = SessionRef.from_mapping(
        {
            "schema_version": "fabric.session_ref/v1alpha1",
            "adapter_id": adapter_id,
            "session_id": str(uuid4()),
        }
    )
    with pytest.raises(FabricRuntimeError) as caught:
        await Fabric().start_runtime(
            resume_config(tmp_path, "workspace-a"),
            base_dir=tmp_path,
            session_ref=reference,
        )
    assert caught.value.code == code
    assert not (tmp_path / "claude-args.jsonl").exists()


async def test_reference_without_keep_state_requires_retained_storage(tmp_path):
    fabric = Fabric()
    config = resume_config(tmp_path, "workspace-a")
    async with await fabric.start_runtime(config, base_dir=tmp_path) as first:
        reference = first.session_ref
    config.runtime.keep_state = False
    with pytest.raises(FabricRuntimeError) as caught:
        await fabric.start_runtime(config, base_dir=tmp_path, session_ref=reference)
    assert caught.value.code == "session_storage_required"


async def test_bundled_claude_code_resumes_conversation_in_another_workspace(
    tmp_path, claude_home, api_server
):
    """The pinned SDK's own Claude Code keeps the identity and the history."""
    os.environ["FABRIC_TEST_API_KEY"] = "test"
    model = {
        "provider": "fabric-test",
        "model": "fabric-echo",
        "base_url": f"{api_server}/v1",
        "api_key_env": "FABRIC_TEST_API_KEY",
    }
    nonce = "conversation-only-" + uuid4().hex
    fabric = Fabric()
    async with await fabric.start_runtime(
        resume_config(tmp_path, "workspace-a", **model), base_dir=tmp_path
    ) as first:
        reference = first.session_ref
        result = await first.invoke(input=nonce)
        assert result.status == "succeeded", result.to_mapping()
        assert result.output["session_id"] == reference.session_id
    shutil.rmtree(claude_home / ".claude" / "projects")
    requests.post(f"{api_server}/_reset", timeout=5)

    async with await fabric.start_runtime(
        resume_config(tmp_path, "workspace-b", **model),
        base_dir=tmp_path,
        session_ref=reference,
    ) as resumed:
        result = await resumed.invoke(input="Use our earlier conversation.")
        assert result.status == "succeeded", result.to_mapping()
        assert result.session_ref == reference
        assert result.output["session_id"] == reference.session_id

    captured = requests.get(f"{api_server}/_requests", timeout=5).json()
    assert nonce in json.dumps(captured[-1]["messages"])
