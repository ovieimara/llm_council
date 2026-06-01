"""
Example: run the LLM council on a single question.

Set the API keys for whichever providers you want active, then run:
    python example.py

Models whose keys are missing are automatically skipped.
"""

import os
from council import Council, CouncilMember, print_result

# ------------------------------------------------------------------
# Define council members
# Remove or comment out any you don't have API keys for.
# ------------------------------------------------------------------

ALL_MEMBERS = [
    CouncilMember(
        name="GPT-4o",
        provider="openai",
        model="gpt-4o",
    ),
    CouncilMember(
        name="Claude Sonnet",
        provider="anthropic",
        model="claude-sonnet-4-6",
    ),
    CouncilMember(
        name="Gemini 1.5 Pro",
        provider="google",
        model="gemini-1.5-pro",
    ),
    CouncilMember(
        name="DeepSeek Chat",
        provider="deepseek",
        model="deepseek-chat",
    ),
    CouncilMember(
        name="Qwen Max",
        provider="qwen",
        model="qwen-max",
    ),
    CouncilMember(
        name="Llama3 (local)",
        provider="ollama",
        model="llama3",
    ),
    CouncilMember(
        name="Qwen2 (local)",
        provider="ollama",
        model="qwen2",
    ),
]

# ------------------------------------------------------------------
# Filter to members whose keys are present
# ------------------------------------------------------------------

KEY_MAP = {
    "openai":    "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "google":    "GOOGLE_API_KEY",
    "deepseek":  "DEEPSEEK_API_KEY",
    "qwen":      "DASHSCOPE_API_KEY",
    "ollama":    None,  # no key required
}

def is_available(member: CouncilMember) -> bool:
    key_env = KEY_MAP.get(member.provider)
    if key_env is None:
        return True  # ollama / local — always try
    return bool(os.environ.get(key_env))

active_members = [m for m in ALL_MEMBERS if is_available(m)]

if not active_members:
    print("No API keys found. Set at least one of:")
    for env in KEY_MAP.values():
        if env:
            print(f"  export {env}=...")
    exit(1)

print(f"Active council members: {[m.name for m in active_members]}")

# ------------------------------------------------------------------
# Pick judge (default: first available Anthropic or OpenAI member)
# ------------------------------------------------------------------

judge = next(
    (m for m in active_members if m.provider in ("anthropic", "openai")),
    active_members[0],
)
print(f"Judge: {judge.name}\n")

# ------------------------------------------------------------------
# Build council
# ------------------------------------------------------------------

def on_done(r):
    if r.error:
        print(f"  [{r.member.name}] ✗ {r.error}")
    else:
        preview = r.text[:80].replace("\n", " ")
        print(f"  [{r.member.name}] ✓ {preview}…")

council = Council(
    members=active_members,
    judge=judge,
    on_member_done=on_done,
)

# ------------------------------------------------------------------
# Ask a question
# ------------------------------------------------------------------

QUESTION = (
    "What is the most important unsolved problem in computer science, "
    "and why does it matter?"
)

result = council.ask(QUESTION)
print_result(result, show_individual=True)
