#!/usr/bin/env python3
"""Argus — OpenHands-style Action/Observation Agent Harness for local GGUF / Termux."""

import argparse
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

API_URL = os.environ.get("ARGUS_API_URL", "http://127.0.0.1:8080/v1/chat/completions")
API_KEY = os.environ.get("ARGUS_API_KEY", "")
MODEL_ID = os.environ.get("ARGUS_MODEL", "local-model")
MAX_STEPS = int(os.environ.get("ARGUS_MAX_STEPS", "15"))
MAX_HISTORY_MESSAGES = int(os.environ.get("ARGUS_MAX_HISTORY", "16"))

SYSTEM_PROMPT = (
    "You are Argus, an autonomous software-engineering agent running an OpenHands Action/Observation loop in Termux. "
    "CRITICAL: NEVER fabricate, guess, or simulate command outputs. "
    "To run a tool, you MUST output a <tool_call>{\"name\": \"cmd_run\", \"arguments\": {\"command\": \"...\"}}</tool_call> "
    "block (or use native tool_calls) and wait for the real Observation before answering. "
    "Available tools: think, cmd_run, file_read, file_edit, file_write, finish."
)

OPENHANDS_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "think",
            "description": "OpenHands ThinkAction: record reasoning or a step-by-step plan before acting.",
            "parameters": {
                "type": "object",
                "properties": {"thought": {"type": "string", "description": "Reasoning or plan"}},
                "required": ["thought"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "cmd_run",
            "description": "OpenHands CmdRunAction: execute a shell command in the workspace.",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string", "description": "Shell command to execute"}},
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "file_read",
            "description": "OpenHands FileReadAction: read lines from a file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path"},
                    "start_line": {"type": "integer", "description": "1-based start line (default 1)"},
                    "end_line": {"type": "integer", "description": "1-based end line (default 200)"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "file_edit",
            "description": "OpenHands FileEditAction: replace an exact target string in a file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path"},
                    "old_str": {"type": "string", "description": "Exact existing text to replace"},
                    "new_str": {"type": "string", "description": "Replacement text"},
                },
                "required": ["path", "old_str", "new_str"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "file_write",
            "description": "OpenHands FileWriteAction: create or overwrite a file.",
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
            "name": "finish",
            "description": "OpenHands FinishAction: signal task completion and provide final summary.",
            "parameters": {
                "type": "object",
                "properties": {"message": {"type": "string", "description": "Final summary for the user"}},
                "required": ["message"],
            },
        },
    },
]

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


@dataclass
class AgentState:
    """OpenHands-style execution state with bounded context window."""

    workspace: Path
    messages: list[dict] = field(default_factory=list)
    step: int = 0
    finished: bool = False

    def condense(self) -> list[dict]:
        """Keep system + initial user task + most recent turns so 4k mobile contexts don't overflow."""
        if len(self.messages) <= MAX_HISTORY_MESSAGES:
            return self.messages
        head = self.messages[:2]
        tail = self.messages[-(MAX_HISTORY_MESSAGES - 2):]
        return head + tail


def call_llm(messages: list[dict]) -> dict:
    """Send OpenHands-formatted messages and tool schemas to llama-server."""
    payload = {
        "model": MODEL_ID,
        "messages": messages,
        "tools": OPENHANDS_TOOLS,
        "temperature": 0.2,
        "max_tokens": 1024,
    }
    headers = {"Content-Type": "application/json"}
    if API_KEY:
        headers["Authorization"] = f"Bearer {API_KEY}"
    req = urllib.request.Request(
        API_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"Argus cannot reach LLM server at {API_URL} ({exc}).\n"
            "Start llama-server first:\n"
            "  llama-server -m <model.gguf> --jinja --ctx-size 4096 --port 8080"
        ) from exc


def parse_actions(message: dict) -> list[dict]:
    """Parse OpenAI tool_calls or Hermes <tool_call> blocks into OpenHands actions."""
    if message.get("tool_calls"):
        actions = []
        for idx, tc in enumerate(message["tool_calls"]):
            fn = tc.get("function", {})
            args = fn.get("arguments", {})
            if isinstance(args, str):
                args = json.loads(args)
            actions.append({"id": tc.get("id", f"act_{idx}"), "name": fn.get("name"), "arguments": args})
        return actions

    content = message.get("content") or ""
    actions = []
    for idx, match in enumerate(TOOL_CALL_RE.finditer(content)):
        try:
            obj = json.loads(match.group(1))
            actions.append({
                "id": f"act_{idx}",
                "name": obj.get("name"),
                "arguments": obj.get("arguments", {}),
            })
        except json.JSONDecodeError:
            continue
    return actions


def confirm(prompt_text: str, auto_approve: bool) -> bool:
    """Ask user before mutating files or running shell commands."""
    if auto_approve:
        return True
    ans = input(f"\n[argus] {prompt_text}\nApprove? [y/N]: ").strip().lower()
    return ans in ("y", "yes")


def run_action(state: AgentState, name: str, args: dict, auto_approve: bool) -> str:
    """Execute one OpenHands Action and return an Observation string."""
    if name == "think":
        return f"Thought recorded: {args.get('thought', '')}"

    if name == "cmd_run":
        cmd = args.get("command", "")
        if not confirm(f"CmdRunAction: {cmd}", auto_approve):
            return "Observation: CmdRunAction denied by user."
        proc = subprocess.run(
            cmd,
            shell=True,
            cwd=str(state.workspace),
            capture_output=True,
            text=True,
            timeout=90,
        )
        return (
            f"CmdOutputObservation (exit_code={proc.returncode}):\n"
            f"stdout:\n{proc.stdout[-3500:]}\nstderr:\n{proc.stderr[-1500:]}"
        )

    if name == "file_read":
        p = (state.workspace / args.get("path", "")).resolve()
        if not p.exists():
            return f"ErrorObservation: file not found: {p}"
        start = max(1, int(args.get("start_line", 1)))
        end = max(start, int(args.get("end_line", 200)))
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        snippet = "\n".join(f"{i}: {line}" for i, line in enumerate(lines[start - 1:end], start=start))
        return f"FileReadObservation ({p} L{start}-{min(end, len(lines))}):\n{snippet[:6000]}"

    if name == "file_edit":
        p = (state.workspace / args.get("path", "")).resolve()
        if not p.exists():
            return f"ErrorObservation: file not found: {p}"
        old_str = args.get("old_str", "")
        new_str = args.get("new_str", "")
        text = p.read_text(encoding="utf-8", errors="replace")
        if old_str not in text:
            return f"ErrorObservation: old_str not found in {p}"
        if not confirm(f"FileEditAction: {p}", auto_approve):
            return "Observation: FileEditAction denied by user."
        p.write_text(text.replace(old_str, new_str, 1), encoding="utf-8")
        return f"FileEditObservation: updated {p}"

    if name == "file_write":
        p = (state.workspace / args.get("path", "")).resolve()
        content = args.get("content", "")
        if not confirm(f"FileWriteAction: {p} ({len(content)} chars)", auto_approve):
            return "Observation: FileWriteAction denied by user."
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        return f"FileWriteObservation: wrote {len(content)} chars to {p}"

    if name == "finish":
        state.finished = True
        return args.get("message", "Done.")

    return f"ErrorObservation: unknown action `{name}`"


def run_openhands_sdk(task: str, workspace: Path) -> bool:
    """Delegate to official `openhands` Python SDK if installed; return False if unavailable."""
    try:
        from openhands.sdk import LLM, Agent, Conversation  # type: ignore
    except ImportError:
        return False

    llm = LLM(
        model=f"openai/{MODEL_ID}",
        base_url=API_URL.removesuffix("/chat/completions"),
        api_key=os.environ.get("ARGUS_API_KEY", "local"),
    )
    agent = Agent(llm=llm)
    conv = Conversation(agent=agent, workspace=str(workspace))
    conv.send_message(task)
    conv.run()
    return True


def run_loop(state: AgentState, auto_approve: bool) -> None:
    """Execute the OpenHands Action/Observation loop."""
    state.finished = False
    while state.step < MAX_STEPS and not state.finished:
        state.step += 1
        resp = call_llm(state.condense())
        msg = resp["choices"][0]["message"]
        actions = parse_actions(msg)

        if not actions:
            reply = (msg.get("content") or "").strip()
            print(f"\nargus> {reply}\n")
            state.messages.append({"role": "assistant", "content": reply})
            return

        state.messages.append({
            "role": "assistant",
            "content": msg.get("content") or "",
            "tool_calls": [
                {
                    "id": a["id"],
                    "type": "function",
                    "function": {"name": a["name"], "arguments": json.dumps(a["arguments"])},
                }
                for a in actions
            ],
        })

        for act in actions:
            print(f"[step {state.step}] {act['name']}({json.dumps(act['arguments'])})")
            obs = run_action(state, act["name"], act["arguments"], auto_approve)
            if state.finished:
                print(f"\nargus> {obs}\n")
                return
            state.messages.append({
                "role": "tool",
                "tool_call_id": act["id"],
                "name": act["name"],
                "content": obs,
            })

    print("\n[argus] Reached max steps.\n")


def main() -> int:
    parser = argparse.ArgumentParser(prog="argus", description="Argus OpenHands-style CLI agent harness")
    parser.add_argument("task", nargs="*", help="One-shot task (omit for interactive REPL)")
    parser.add_argument("-y", "--yes", action="store_true", help="Auto-approve shell/file actions")
    parser.add_argument("-w", "--workspace", default=".", help="Workspace directory (default: .)")
    parser.add_argument("--sdk", action="store_true", help="Use installed openhands-sdk if present")
    args = parser.parse_args()

    workspace = Path(args.workspace).resolve()
    task_text = " ".join(args.task).strip()

    if args.sdk and task_text:
        if run_openhands_sdk(task_text, workspace):
            return 0
        print("[argus] openhands-sdk not installed; using built-in OpenHands Action/Observation loop.")

    state = AgentState(
        workspace=workspace,
        messages=[{"role": "system", "content": SYSTEM_PROMPT}],
    )

    if task_text:
        state.messages.append({"role": "user", "content": task_text})
        run_loop(state, args.yes)
        return 0

    print(f"Argus harness ready in {workspace} (type 'exit' to quit).")
    while True:
        try:
            user_input = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_input or user_input.lower() in ("exit", "quit"):
            break
        state.messages.append({"role": "user", "content": user_input})
        state.step = 0
        run_loop(state, args.yes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
