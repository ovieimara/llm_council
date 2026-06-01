#!/usr/bin/env python3
"""
LLM Council CLI

Usage
-----
# Single question
python cli.py ask "What is the P vs NP problem?"

# Interactive REPL
python cli.py chat

# List configured providers
python cli.py members

# Override judge
python cli.py ask "Best sorting algorithm?" --judge openai

# Skip individual members
python cli.py ask "..." --skip google --skip ollama

# Hide individual responses, show synthesis only (streamed)
python cli.py ask "..." --no-individual

# Disable streaming (wait for full synthesis before printing)
python cli.py ask "..." --no-stream

# Pipe a question from stdin
echo "Explain monads" | python cli.py ask -

Options
-------
COUNCIL_CONFIG   Path to a JSON config file.
                 Falls back to built-in defaults if not set.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Optional

# Load .env from the same directory as this script
_env_path = Path(__file__).parent / ".env"
if _env_path.exists():
    for _line in _env_path.read_text().splitlines():
        _line = _line.strip()
        if _line and not _line.startswith("#") and "=" in _line:
            _k, _v = _line.split("=", 1)
            os.environ.setdefault(_k.strip(), _v.strip())

from council import (
    Council,
    CouncilMember,
    MemberResponse,
    CouncilResult,
    _conf_bar,
    print_result,
)
from profiles import ALL_PROFILES, assign

# ---------------------------------------------------------------------------
# Provider pool — ordered by preference for profile assignment
# ---------------------------------------------------------------------------

KEY_MAP: dict[str, Optional[str]] = {
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "google": "GOOGLE_API_KEY",
    "deepseek": "DEEPSEEK_API_KEY",
    "qwen": "DASHSCOPE_API_KEY",
    "ollama": None,
}

# Default provider+model for each slot, in preference order.
# The first available provider wins for each profile.
PROVIDER_POOL: list[tuple[str, str]] = [
    ("openai", "gpt-4o"),
    ("anthropic", "claude-sonnet-4-6"),
    ("google", "gemini-1.5-pro"),
    ("deepseek", "deepseek-chat"),
    ("qwen", "qwen-max"),
    ("ollama", "llama3:latest"),
    ("ollama", "mistral:latest"),
    ("ollama", "deepseek-llm:7b"),
    ("ollama", "qwen2:latest"),
    ("ollama", "deepseek-coder:6.7b"),
]


def _is_available(provider: str) -> bool:
    env = KEY_MAP.get(provider)
    return env is None or bool(os.environ.get(env))


def _available_providers() -> list[tuple[str, str]]:
    return [(p, m) for p, m in PROVIDER_POOL if _is_available(p)]


def _build_members(skip: list[str]) -> list[CouncilMember]:
    """
    Assign each personality profile to an available provider, round-robin.
    If a custom COUNCIL_CONFIG is set it overrides this logic entirely.
    """
    config_path = os.environ.get("COUNCIL_CONFIG")
    if config_path:
        with open(config_path) as f:
            data = json.load(f)
        raw = data.get("members", [])
        skip_lower = {s.lower() for s in skip}
        return [
            CouncilMember(**d)
            for d in raw
            if d["provider"].lower() not in skip_lower
            and d["name"].lower() not in skip_lower
            and _is_available(d["provider"])
        ]

    skip_lower = {s.lower() for s in skip}
    pool = [(p, m) for p, m in _available_providers() if p not in skip_lower]

    if not pool:
        return []

    members = []
    for i, profile in enumerate(ALL_PROFILES):
        if profile.name.lower() in skip_lower:
            continue
        provider, model = pool[i % len(pool)]
        members.append(assign(profile, provider, model))
    return members


def _pick_judge(
    members: list[CouncilMember], preference: Optional[str]
) -> CouncilMember:
    if preference:
        pref = preference.lower()
        match = next(
            (m for m in members if m.provider == pref or m.name.lower() == pref), None
        )
        if match:
            return match
        print(
            f"[warn] Judge '{preference}' not found or unavailable; using default.",
            file=sys.stderr,
        )
    for provider in ("anthropic", "openai"):
        match = next((m for m in members if m.provider == provider), None)
        if match:
            return match
    return members[0]


# ---------------------------------------------------------------------------
# Callbacks
# ---------------------------------------------------------------------------


def _make_member_callback(show: bool):
    """Print each member's result as it arrives, including confidence bar."""

    def callback(r: MemberResponse):
        if not show:
            return
        conf = _conf_bar(r.confidence)
        if r.error:
            print(f"  [{r.member.name}] ✗ {r.error}")
        else:
            preview = r.text[:80].replace("\n", " ")
            print(f"  [{r.member.name}]{conf}  {preview}…")

    return callback


def _make_judge_token_callback(stream: bool):
    """
    Streaming: print each token immediately.
    Non-streaming: buffer silently (council.py default streams to stdout;
    we override with a no-op here and print the full synthesis later).
    """
    if stream:
        buf: list[str] = []

        def on_token(t: str):
            print(t, end="", flush=True)
            buf.append(t)

        on_token._buf = buf  # type: ignore[attr-defined]
        return on_token
    else:
        # collect without printing — we'll print the full block after
        buf2: list[str] = []

        def on_token_silent(t: str):
            buf2.append(t)

        on_token_silent._buf = buf2  # type: ignore[attr-defined]
        return on_token_silent


# ---------------------------------------------------------------------------
# Shared run logic
# ---------------------------------------------------------------------------


def _run_council(prompt: str, args) -> CouncilResult:
    members = _build_members(args.skip or [])
    if not members:
        print(
            "Error: no available council members. Check your API keys.", file=sys.stderr
        )
        sys.exit(1)

    judge = _pick_judge(members, args.judge)
    stream = not getattr(args, "no_stream", False)
    show_individual = not getattr(args, "no_individual", False)

    print(f"Council : {[m.name for m in members]}")
    print(f"Judge   : {judge.name}  (streaming: {'yes' if stream else 'no'})\n")

    if show_individual:
        print("── Waiting for panel responses… ──")

    on_member = _make_member_callback(show=show_individual)
    on_token = _make_judge_token_callback(stream=stream)

    council = Council(
        members=members,
        judge=judge,
        on_member_done=on_member,
        on_judge_token=on_token,
    )

    hr = "─" * 60
    if show_individual:
        print(f"\n{hr}")
    print(f"⚖  SYNTHESIS  (judge: {judge.name})")
    print(hr)

    result = asyncio.run(council.deliberate(prompt))

    if not stream:
        # print buffered synthesis now
        print(result.synthesis)

    print(f"\n{hr}")

    if show_individual:
        # Reprint individual responses with full text + confidence bars
        print(f"\n── Individual responses ──")
        for r in result.responses:
            print(f"\n▶ {r.member.name} ({r.member.provider}/{r.member.model})")
            print(_conf_bar(r.confidence))
            if r.error:
                print(f"  ✗ ERROR: {r.error}")
            else:
                for line in r.text.splitlines():
                    print(f"  {line}")

    return result


# ---------------------------------------------------------------------------
# Sub-commands
# ---------------------------------------------------------------------------


def cmd_members(args):
    members = _build_members(skip=[])
    if not members:
        print("No available providers. Set at least one API key.")
        return
    print(f"\n{'PROFILE':<26} {'PROVIDER':<12} {'MODEL':<28} TEMP")
    print("─" * 76)
    for m in members:
        print(f"{m.name:<26} {m.provider:<12} {m.model:<28} {m.temperature}")
    print(f"\nAvailable providers : {[p for p, _ in _available_providers()]}")
    print(
        f"Missing providers   : {[p for p, _ in PROVIDER_POOL if not _is_available(p)]}"
    )


def cmd_ask(args):
    prompt = sys.stdin.read().strip() if args.prompt == "-" else args.prompt
    if not prompt:
        print("Error: empty prompt.", file=sys.stderr)
        sys.exit(1)

    result = _run_council(prompt, args)

    if args.output:
        _save_result(result, args.output)
        print(f"\nSaved to {args.output}")


def cmd_chat(args):
    members = _build_members(args.skip or [])
    if not members:
        print(
            "Error: no available council members. Check your API keys.", file=sys.stderr
        )
        sys.exit(1)

    judge = _pick_judge(members, args.judge)
    print(f"Council REPL — {len(members)} members, judge: {judge.name}")
    print("Type 'quit' or Ctrl-D to exit.\n")

    while True:
        try:
            prompt = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break

        if not prompt:
            continue
        if prompt.lower() in ("quit", "exit", "q"):
            break

        result = _run_council(prompt, args)

        if args.output:
            _save_result(result, args.output, append=True)


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------


def _save_result(result: CouncilResult, path: str, append: bool = False):
    mode = "a" if append else "w"
    with open(path, mode) as f:
        f.write(f"# PROMPT\n{result.prompt}\n\n")
        for r in result.responses:
            conf_str = f"{r.confidence:.2f}" if r.confidence is not None else "n/a"
            f.write(f"## {r.member.name}  (confidence: {conf_str})\n")
            f.write((r.error or r.text) + "\n\n")
        f.write(f"## SYNTHESIS (judge: {result.judge.name})\n{result.synthesis}\n\n")
        f.write("---\n\n")


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------


def _add_common(p):
    p.add_argument("--judge", metavar="PROVIDER_OR_NAME")
    p.add_argument("--skip", action="append", metavar="PROVIDER_OR_NAME")
    p.add_argument(
        "--no-individual",
        action="store_true",
        help="Hide per-model responses; show synthesis only.",
    )
    p.add_argument(
        "--no-stream",
        action="store_true",
        help="Buffer synthesis instead of streaming tokens.",
    )
    p.add_argument(
        "--output", metavar="FILE", help="Save/append results to a markdown file."
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="council",
        description="LLM Council — multi-model voting with judge synthesis.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("members", help="List configured council members and availability.")

    p_ask = sub.add_parser("ask", help="Ask the council a single question.")
    p_ask.add_argument("prompt", help="Question (use '-' to read from stdin).")
    _add_common(p_ask)

    p_chat = sub.add_parser("chat", help="Interactive multi-turn REPL.")
    _add_common(p_chat)

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    {"members": cmd_members, "ask": cmd_ask, "chat": cmd_chat}[args.command](args)


if __name__ == "__main__":
    main()
