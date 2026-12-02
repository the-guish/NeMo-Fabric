#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deterministic Claude Code control-protocol fixture.

Given ``--session-id`` or ``--resume``, it keeps the conversation like Claude
Code, in ``$CLAUDE_CONFIG_DIR/projects/<project key of the working folder>/<id>.jsonl``
(default ``~/.claude``): ``--session-id`` names a new conversation and
``--resume`` continues a stored one. Otherwise it keeps no transcript.
"""

import json
import os
import re
import sys
import unicodedata
import uuid
from pathlib import Path

SESSION_ID = "11111111-1111-4111-8111-111111111111"

with open(os.environ["MOCK_CLAUDE_CLI_LOG"], "a", encoding="utf-8") as stream:
    stream.write(json.dumps(sys.argv[1:]) + "\n")

if env_log := os.environ.get("MOCK_CLAUDE_CLI_ENV_LOG"):
    with open(env_log, "a", encoding="utf-8") as stream:
        stream.write(
            json.dumps(
                {
                    "ANTHROPIC_BASE_URL": os.environ.get("ANTHROPIC_BASE_URL"),
                    "NEMO_RELAY_GATEWAY_URL": os.environ.get("NEMO_RELAY_GATEWAY_URL"),
                }
            )
            + "\n"
        )


def project_key(directory):
    """Claude Code's project folder name for a working folder."""
    path = unicodedata.normalize("NFC", os.path.realpath(directory))
    key = re.sub(r"[^a-zA-Z0-9]", "-", path)
    if len(key) <= 200:
        return key
    value = 0
    for character in path:
        value = ((value << 5) - value + ord(character)) & 0xFFFFFFFF
    value = abs(value - (1 << 32) if value >= 1 << 31 else value)
    digits, suffix = "0123456789abcdefghijklmnopqrstuvwxyz", ""
    while value:
        value, digit = divmod(value, 36)
        suffix = digits[digit] + suffix
    return f"{key[:200]}-{suffix or '0'}"


def option(name):
    prefix = f"--{name}="
    return next(
        (
            argument[len(prefix) :]
            for argument in sys.argv
            if argument.startswith(prefix)
        ),
        None,
    )


resume = option("resume")
durable = resume or option("session-id")
session_id = durable or SESSION_ID
config_dir = os.environ.get("CLAUDE_CONFIG_DIR") or str(Path.home() / ".claude")
transcript = (
    Path(config_dir) / "projects" / project_key(os.getcwd()) / f"{session_id}.jsonl"
)
if resume and not transcript.is_file():
    sys.stderr.write(f"No conversation found with session ID: {resume}\n")
    raise SystemExit(1)
prompts = []
if durable and transcript.is_file():
    for line in transcript.read_text(encoding="utf-8").splitlines():
        entry = json.loads(line)
        if entry.get("type") == "user":
            prompts.append(entry["message"]["content"])


def record(entry_type, message):
    if not durable:
        return
    transcript.parent.mkdir(parents=True, exist_ok=True)
    with transcript.open("a", encoding="utf-8") as stream:
        entry = {
            "type": entry_type,
            "uuid": str(uuid.uuid4()),
            "sessionId": session_id,
            "isSidechain": False,
            "cwd": os.getcwd(),
            "message": message,
        }
        stream.write(json.dumps(entry) + "\n")


for line in sys.stdin:
    message = json.loads(line)
    if message.get("type") == "control_request":
        print(
            json.dumps(
                {
                    "type": "control_response",
                    "response": {
                        "subtype": "success",
                        "request_id": message["request_id"],
                        "response": {"commands": [], "output_style": "default"},
                    },
                }
            ),
            flush=True,
        )
        continue
    if message.get("type") != "user":
        continue
    prompt = message["message"]["content"]
    record("user", {"role": "user", "content": prompt})
    prompts.append(prompt)
    if history_log := os.environ.get("MOCK_CLAUDE_CLI_HISTORY_LOG"):
        with open(history_log, "a", encoding="utf-8") as stream:
            stream.write(
                json.dumps({"session_id": session_id, "prompts": prompts}) + "\n"
            )
    if prompt == os.environ.get("MOCK_CLAUDE_CLI_EXIT_ON"):
        # Lose the process mid-turn, after Claude Code recorded the request.
        raise SystemExit(1)
    content = [{"type": "text", "text": "mock Claude response"}]
    record(
        "assistant",
        {"role": "assistant", "content": content, "stop_reason": "end_turn"},
    )
    print(
        json.dumps(
            {
                "type": "assistant",
                "message": {
                    "role": "assistant",
                    "content": content,
                    "model": "claude-test-model",
                    "usage": {"input_tokens": 1, "output_tokens": 2},
                },
                "session_id": session_id,
            }
        ),
        flush=True,
    )
    print(
        json.dumps(
            {
                "type": "result",
                "subtype": "success",
                "duration_ms": 10,
                "duration_api_ms": 8,
                "is_error": False,
                "num_turns": 1,
                "session_id": session_id,
                "total_cost_usd": 0.001,
                "usage": {"input_tokens": 1, "output_tokens": 2},
                "result": "mock Claude response",
            }
        ),
        flush=True,
    )
