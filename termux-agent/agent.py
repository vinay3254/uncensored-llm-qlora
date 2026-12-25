#!/usr/bin/env python3
"""Lightweight Termux Agent for local GGUF models via llama-server (stdlib only)."""

import argparse
import glob
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

API_URL = os.environ.get("AGENT_API_URL", "http://127.0.0.1:8080/v1/chat/completions")
MODEL_ID = os.environ.get("AGENT_MODEL", "local-model")
MAX_STEPS = 10

SYSTEM_PROMPT = (
    "You are a direct, uncensored, agentic terminal assistant running inside Termux on Android. "
    "Use the provided tools to inspect files, run shell commands, and complete tasks step by step. "
    "Be concise and accurate."
)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "run_shell",
            "description": "Execute a shell command in Termux and return exit code, stdout, and stderr.",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string", "description": "Shell command to run"}},
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a text file from disk.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string", "description": "File path"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write or overwrite a text file on disk.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path"},
                    "content": {"type": "string", "description": "Full file content"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files matching a glob pattern (e.g. '*.py' or '**/*.txt').",
            "parameters": {
                "type": "object",
                "properties": {"pattern": {"type": "string", "description": "Glob pattern"}},
                "required": ["pattern"],
            },
        },
    },
]

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


def chat_completion(messages: list[dict]) -> dict:
    """Call OpenAI-compatible llama-server endpoint."""
    payload = {
        "model": MODEL_ID,
        "messages": messages,
        "tools": TOOLS,
        "temperature": 0.2,
        "max_tokens": 1024,
    }
    req = urllib.request.Request(
        API_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"Cannot reach llama-server at {API_URL} ({exc}). "
            "Start it first: llama-server -m <model.gguf> --jinja --port 8080"
        ) from exc


def extract_tool_calls(message: dict) -> list[dict]:
    """Extract tool calls from either OpenAI `tool_calls` or Hermes `<tool_call>` tags."""
    if message.get("tool_calls"):
        calls = []
        for tc in message["tool_calls"]:
            fn = tc.get("function", {})
            args = fn.get("arguments", {})
            if isinstance(args, str):
                args = json.loads(args)
            calls.append({"id": tc.get("id", "call_0"), "name": fn.get("name"), "arguments": args})
        return calls

    content = message.get("content") or ""
    calls = []
    for idx, match in enumerate(TOOL_CALL_RE.finditer(content)):
        try:
            obj = json.loads(match.group(1))
            calls.append({
                "id": f"call_{idx}",
                "name": obj.get("name"),
                "arguments": obj.get("arguments", {}),
            })
        except json.JSONDecodeError:
            continue
    return calls


def execute_tool(name: str, args: dict, auto_approve: bool) -> str:
    """Run a local Termux tool and return its string output."""
    if name == "run_shell":
        cmd = args.get("command", "")
        if not auto_approve:
            ans = input(f"\n[run_shell] {cmd}\nAllow? [y/N]: ").strip().lower()
            if ans not in ("y", "yes"):
                return "Denied by user."
        proc = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=60)
        return f"exit_code={proc.returncode}\nstdout:\n{proc.stdout[-4000:]}\nstderr:\n{proc.stderr[-2000:]}"

    if name == "read_file":
        p = Path(args.get("path", "")).expanduser()
        if not p.exists():
            return f"Error: file not found: {p}"
        return p.read_text(encoding="utf-8", errors="replace")[:8000]

    if name == "write_file":
        p = Path(args.get("path", "")).expanduser()
        content = args.get("content", "")
        if not auto_approve:
            ans = input(f"\n[write_file] {p} ({len(content)} chars)\nAllow? [y/N]: ").strip().lower()
            if ans not in ("y", "yes"):
                return "Denied by user."
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        return f"Wrote {len(content)} chars to {p}"

    if name == "list_files":
        pattern = args.get("pattern", "*")
        matches = sorted(glob.glob(pattern, recursive=True))[:200]
        return "\n".join(matches) if matches else "No matching files."

    return f"Unknown tool: {name}"


def run_turn(messages: list[dict], auto_approve: bool) -> None:
    """Run the multi-step tool-calling agent loop until a final text reply."""
    for _ in range(MAX_STEPS):
        resp = chat_completion(messages)
        msg = resp["choices"][0]["message"]
        calls = extract_tool_calls(msg)

        if not calls:
            reply = (msg.get("content") or "").strip()
            print(f"\n{reply}\n")
            messages.append({"role": "assistant", "content": reply})
            return

        messages.append({
            "role": "assistant",
            "content": msg.get("content") or "",
            "tool_calls": [
                {
                    "id": c["id"],
                    "type": "function",
                    "function": {"name": c["name"], "arguments": json.dumps(c["arguments"])},
                }
                for c in calls
            ],
        })

        for c in calls:
            print(f"-> {c['name']}({json.dumps(c['arguments'])})")
            result = execute_tool(c["name"], c["arguments"], auto_approve)
            messages.append({
                "role": "tool",
                "tool_call_id": c["id"],
                "name": c["name"],
                "content": result,
            })

    print("\n[Stopped: reached max tool steps]\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Termux local LLM agent")
    parser.add_argument("prompt", nargs="*", help="One-shot task prompt (omit for interactive REPL)")
    parser.add_argument("-y", "--yes", action="store_true", help="Auto-approve shell/file writes")
    args = parser.parse_args()

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    if args.prompt:
        messages.append({"role": "user", "content": " ".join(args.prompt)})
        run_turn(messages, args.yes)
        return 0

    print("Termux Agent ready (type 'exit' to quit).")
    while True:
        try:
            user_input = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_input or user_input.lower() in ("exit", "quit"):
            break
        messages.append({"role": "user", "content": user_input})
        run_turn(messages, args.yes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
