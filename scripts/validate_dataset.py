#!/usr/bin/env python3
"""Validate ChatML / tool-calling JSONL datasets before QLoRA fine-tuning."""

import json
import sys
from pathlib import Path


def validate_jsonl(path: Path) -> int:
    """Validate each line has a non-empty `messages` list of valid turns."""
    if not path.exists():
        print(f"Error: file not found: {path}", file=sys.stderr)
        return 1

    valid_roles = {"system", "user", "assistant", "tool"}
    total = 0
    errors = 0

    with path.open("r", encoding="utf-8") as f:
        for lineno, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line:
                continue
            total += 1
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                print(f"Line {lineno}: invalid JSON ({exc})", file=sys.stderr)
                errors += 1
                continue

            messages = record.get("messages")
            if not isinstance(messages, list) or len(messages) < 2:
                print(f"Line {lineno}: `messages` must be a list with >= 2 turns", file=sys.stderr)
                errors += 1
                continue

            for idx, msg in enumerate(messages):
                role = msg.get("role")
                content = msg.get("content")
                has_tool_calls = role == "assistant" and isinstance(msg.get("tool_calls"), list) and len(msg["tool_calls"]) > 0
                valid_content = isinstance(content, str) and (bool(content.strip()) or has_tool_calls)
                if role not in valid_roles or not valid_content:
                    print(f"Line {lineno} msg {idx}: invalid role/content", file=sys.stderr)
                    errors += 1
                    break

    print(f"Checked {total} records in {path}: {errors} error(s).")
    return 1 if errors else 0


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/sample_dataset.jsonl")
    raise SystemExit(validate_jsonl(target))
