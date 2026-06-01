"""
LLM Council — multi-model voting system with judge synthesis.

Each council member is queried in parallel; a configurable judge LLM
reads all responses and produces a single synthesized answer.

New in this version
-------------------
- Confidence scoring  : each member self-reports a 0–1 confidence score,
                        which is parsed from the response and shown in output.
- Streaming synthesis : the judge streams tokens as they're generated so you
                        see the synthesis appearing in real time.

Supported providers
-------------------
- OpenAI        (gpt-4o, gpt-4-turbo, …)
- Anthropic     (claude-opus-4-6, claude-sonnet-4-6, …)
- Google        (gemini-1.5-pro, gemini-2.0-flash, …)
- Ollama        (llama3, mistral, qwen2, …  — local)
- DeepSeek      (deepseek-chat, deepseek-reasoner)
- Qwen          (qwen-max, qwen-plus, …  — via DashScope)

Install deps
------------
pip install openai anthropic google-generativeai httpx

Set env vars
------------
OPENAI_API_KEY
ANTHROPIC_API_KEY
GOOGLE_API_KEY
DASHSCOPE_API_KEY          # Qwen / Alibaba Cloud
DEEPSEEK_API_KEY
OLLAMA_HOST                # default http://localhost:11434
"""

from __future__ import annotations

import asyncio
import os
import re
import sys
from dataclasses import dataclass
from typing import AsyncIterator, Callable, Optional

# Ollama runs one model at a time; serialize all calls to avoid timeouts.
_OLLAMA_SEM: Optional[asyncio.Semaphore] = None


def _ollama_sem() -> asyncio.Semaphore:
    global _OLLAMA_SEM
    if _OLLAMA_SEM is None:
        _OLLAMA_SEM = asyncio.Semaphore(1)
    return _OLLAMA_SEM


# ---------------------------------------------------------------------------
# Confidence extraction
# ---------------------------------------------------------------------------

_CONF_RE = re.compile(
    r"\bCONFIDENCE:\s*([01](?:\.\d+)?)\s*$", re.IGNORECASE | re.MULTILINE
)

# Injected at the end of every member's system prompt so they self-report.
_CONFIDENCE_INSTRUCTION = (
    "\n\nAt the very end of your response, on its own line, write exactly:\n"
    "CONFIDENCE: <score>\n"
    "where <score> is a number from 0.0 (completely unsure) to 1.0 (fully certain). "
    "Do not omit this line."
)


def _extract_confidence(text: str) -> tuple[str, Optional[float]]:
    """Return (clean_text, confidence) — strips the CONFIDENCE line from text."""
    m = _CONF_RE.search(text)
    if m:
        score = float(m.group(1))
        clean = text[: m.start()].rstrip()
        return clean, score
    return text, None


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class CouncilMember:
    """Describes one model on the council."""

    name: str
    provider: str  # "openai" | "anthropic" | "google" | "ollama" | "deepseek" | "qwen"
    model: str
    system_prompt: str = "You are a helpful, concise assistant."
    temperature: float = 0.7


@dataclass
class MemberResponse:
    member: CouncilMember
    text: str
    confidence: Optional[float] = None  # 0.0 – 1.0, None if not reported
    error: Optional[str] = None


@dataclass
class CouncilResult:
    prompt: str
    responses: list[MemberResponse]
    synthesis: str
    judge: CouncilMember


# ---------------------------------------------------------------------------
# Per-provider: non-streaming callers (panel members)
# ---------------------------------------------------------------------------


def _member_system(member: CouncilMember) -> str:
    return member.system_prompt + _CONFIDENCE_INSTRUCTION


async def _call_openai(member: CouncilMember, prompt: str) -> str:
    from openai import AsyncOpenAI

    client = AsyncOpenAI(api_key=os.environ["OPENAI_API_KEY"])
    resp = await client.chat.completions.create(
        model=member.model,
        messages=[
            {"role": "system", "content": _member_system(member)},
            {"role": "user", "content": prompt},
        ],
        temperature=member.temperature,
    )
    return resp.choices[0].message.content.strip()


async def _call_anthropic(member: CouncilMember, prompt: str) -> str:
    import anthropic

    client = anthropic.AsyncAnthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    resp = await client.messages.create(
        model=member.model,
        max_tokens=2048,
        system=_member_system(member),
        messages=[{"role": "user", "content": prompt}],
        temperature=member.temperature,
    )
    return resp.content[0].text.strip()


async def _call_google(member: CouncilMember, prompt: str) -> str:
    import google.generativeai as genai

    genai.configure(api_key=os.environ["GOOGLE_API_KEY"])
    model = genai.GenerativeModel(
        model_name=member.model,
        system_instruction=_member_system(member),
        generation_config={"temperature": member.temperature},
    )
    resp = await asyncio.get_event_loop().run_in_executor(
        None, lambda: model.generate_content(prompt)
    )
    return resp.text.strip()


async def _call_ollama(member: CouncilMember, prompt: str) -> str:
    import httpx

    host = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
    payload = {
        "model": member.model,
        "messages": [
            {"role": "system", "content": _member_system(member)},
            {"role": "user", "content": prompt},
        ],
        "stream": False,
        "options": {"temperature": member.temperature},
    }
    async with _ollama_sem():
        async with httpx.AsyncClient(timeout=300) as client:
            r = await client.post(f"{host}/api/chat", json=payload)
            r.raise_for_status()
            return r.json()["message"]["content"].strip()


def _openai_compat_client(provider: str):
    from openai import AsyncOpenAI

    if provider == "deepseek":
        return AsyncOpenAI(
            api_key=os.environ["DEEPSEEK_API_KEY"],
            base_url="https://api.deepseek.com",
        )
    if provider == "qwen":
        return AsyncOpenAI(
            api_key=os.environ["DASHSCOPE_API_KEY"],
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        )
    raise ValueError(provider)


async def _call_openai_compat(member: CouncilMember, prompt: str) -> str:
    client = _openai_compat_client(member.provider)
    resp = await client.chat.completions.create(
        model=member.model,
        messages=[
            {"role": "system", "content": _member_system(member)},
            {"role": "user", "content": prompt},
        ],
        temperature=member.temperature,
    )
    return resp.choices[0].message.content.strip()


_DISPATCH: dict[str, Callable] = {
    "openai": _call_openai,
    "anthropic": _call_anthropic,
    "google": _call_google,
    "ollama": _call_ollama,
    "deepseek": _call_openai_compat,
    "qwen": _call_openai_compat,
}


async def _query_member(member: CouncilMember, prompt: str) -> MemberResponse:
    caller = _DISPATCH.get(member.provider)
    if caller is None:
        return MemberResponse(
            member=member, text="", error=f"Unknown provider: {member.provider}"
        )
    try:
        raw = await caller(member, prompt)
        text, confidence = _extract_confidence(raw)
        return MemberResponse(member=member, text=text, confidence=confidence)
    except Exception as e:
        return MemberResponse(member=member, text="", error=f"{type(e).__name__}: {e}")


# ---------------------------------------------------------------------------
# Per-provider: streaming callers (judge only)
# ---------------------------------------------------------------------------


async def _stream_openai(
    member: CouncilMember, prompt: str, system: str
) -> AsyncIterator[str]:
    from openai import AsyncOpenAI

    client = AsyncOpenAI(api_key=os.environ["OPENAI_API_KEY"])
    stream = await client.chat.completions.create(
        model=member.model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        temperature=member.temperature,
        stream=True,
    )
    async for chunk in stream:
        delta = chunk.choices[0].delta.content
        if delta:
            yield delta


async def _stream_anthropic(
    member: CouncilMember, prompt: str, system: str
) -> AsyncIterator[str]:
    import anthropic

    client = anthropic.AsyncAnthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    async with client.messages.stream(
        model=member.model,
        max_tokens=2048,
        system=system,
        messages=[{"role": "user", "content": prompt}],
        temperature=member.temperature,
    ) as stream:
        async for text in stream.text_stream:
            yield text


async def _stream_google(
    member: CouncilMember, prompt: str, system: str
) -> AsyncIterator[str]:
    """Google SDK streaming runs in a thread; we chunk on sentences for simplicity."""
    import google.generativeai as genai

    genai.configure(api_key=os.environ["GOOGLE_API_KEY"])
    model = genai.GenerativeModel(
        model_name=member.model,
        system_instruction=system,
        generation_config={"temperature": member.temperature},
    )

    queue: asyncio.Queue[Optional[str]] = asyncio.Queue()
    loop = asyncio.get_event_loop()

    def _run():
        try:
            for chunk in model.generate_content(prompt, stream=True):
                loop.call_soon_threadsafe(queue.put_nowait, chunk.text)
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, None)

    loop.run_in_executor(None, _run)
    while True:
        token = await queue.get()
        if token is None:
            break
        yield token


async def _stream_ollama(
    member: CouncilMember, prompt: str, system: str
) -> AsyncIterator[str]:
    import httpx, json as _json

    host = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
    payload = {
        "model": member.model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        "stream": True,
        "options": {"temperature": member.temperature},
    }
    async with _ollama_sem():
        async with httpx.AsyncClient(timeout=300) as client:
            async with client.stream("POST", f"{host}/api/chat", json=payload) as r:
                r.raise_for_status()
                async for line in r.aiter_lines():
                    if line:
                        data = _json.loads(line)
                        token = data.get("message", {}).get("content", "")
                        if token:
                            yield token


async def _stream_openai_compat(
    member: CouncilMember, prompt: str, system: str
) -> AsyncIterator[str]:
    client = _openai_compat_client(member.provider)
    async with client.chat.completions.stream(
        model=member.model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        temperature=member.temperature,
    ) as stream:
        async for chunk in stream:
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta


_STREAM_DISPATCH: dict[str, Callable] = {
    "openai": _stream_openai,
    "anthropic": _stream_anthropic,
    "google": _stream_google,
    "ollama": _stream_ollama,
    "deepseek": _stream_openai_compat,
    "qwen": _stream_openai_compat,
}

JUDGE_SYSTEM = (
    "You are a senior analyst synthesizing answers from a panel of AI models. "
    "Be concise — lead with the answer, follow with reasoning."
)


async def _stream_judge(
    member: CouncilMember,
    prompt: str,
    on_token: Callable[[str], None],
) -> str:
    """Stream judge tokens, calling on_token for each, and return full text."""
    streamer = _STREAM_DISPATCH.get(member.provider)
    if streamer is None:
        # fallback: non-streaming
        resp = await _query_member(member, prompt)
        on_token(resp.text)
        return resp.text

    buf: list[str] = []
    try:
        async for token in streamer(member, prompt, JUDGE_SYSTEM):
            on_token(token)
            buf.append(token)
    except Exception as e:
        err = f"\n[Judge streaming error: {type(e).__name__}: {e}]"
        on_token(err)
        buf.append(err)
    return "".join(buf)


# ---------------------------------------------------------------------------
# Judge prompt
# ---------------------------------------------------------------------------


def _build_judge_prompt(original_prompt: str, responses: list[MemberResponse]) -> str:
    parts = [
        "Original question asked to all models:",
        f'"""\n{original_prompt}\n"""',
        "",
        "Each model's response and self-reported confidence follow:",
    ]
    for r in responses:
        tag = r.member.name
        conf = f"  [confidence: {r.confidence:.2f}]" if r.confidence is not None else ""
        if r.error:
            parts.append(f"\n[{tag}] ERROR: {r.error}")
        else:
            parts.append(f"\n[{tag}]{conf}\n{r.text}")

    parts += [
        "",
        "Your task:",
        "1. Identify where models agree and where they differ.",
        "2. Weight higher-confidence answers more heavily; note low-confidence outliers.",
        "3. Discount or explain any errors.",
        "4. Produce a single, well-reasoned synthesized answer.",
    ]
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Council
# ---------------------------------------------------------------------------


@dataclass
class Council:
    """
    Parameters
    ----------
    members : list[CouncilMember]
        Panel of models queried in parallel.
    judge : CouncilMember | None
        Model that synthesizes. Defaults to first member.
    on_member_done : callback(MemberResponse)
        Called as each panel member finishes.
    on_judge_token : callback(str)
        Called with each streamed token from the judge.
        Defaults to printing to stdout with flush.
    """

    members: list[CouncilMember]
    judge: Optional[CouncilMember] = None
    on_member_done: Optional[Callable[[MemberResponse], None]] = None
    on_judge_token: Optional[Callable[[str], None]] = None

    def __post_init__(self):
        if not self.members:
            raise ValueError("Council must have at least one member.")
        if self.judge is None:
            self.judge = self.members[0]
        if self.on_judge_token is None:
            self.on_judge_token = lambda t: (print(t, end="", flush=True))

    async def deliberate(self, prompt: str) -> CouncilResult:
        # 1. Query all members in parallel
        tasks = [_query_member(m, prompt) for m in self.members]
        responses: list[MemberResponse] = []
        for coro in asyncio.as_completed(tasks):
            r = await coro
            responses.append(r)
            if self.on_member_done:
                self.on_member_done(r)

        # 2. Build judge prompt
        judge_prompt = _build_judge_prompt(prompt, responses)

        # 3. Stream synthesis
        synthesis = await _stream_judge(self.judge, judge_prompt, self.on_judge_token)

        return CouncilResult(
            prompt=prompt,
            responses=responses,
            synthesis=synthesis,
            judge=self.judge,
        )

    def ask(self, prompt: str) -> CouncilResult:
        """Synchronous wrapper around deliberate()."""
        return asyncio.run(self.deliberate(prompt))


# ---------------------------------------------------------------------------
# Pretty printer
# ---------------------------------------------------------------------------


def _conf_bar(score: Optional[float], width: int = 10) -> str:
    if score is None:
        return "  [confidence: n/a]"
    filled = round(score * width)
    bar = "█" * filled + "░" * (width - filled)
    return f"  [confidence: {bar} {score:.2f}]"


def print_result(result: CouncilResult, show_individual: bool = True) -> None:
    hr = "─" * 60
    print(f"\n{hr}")
    print(f"PROMPT: {result.prompt}")
    print(hr)

    if show_individual:
        for r in result.responses:
            print(f"\n▶ {r.member.name} ({r.member.provider}/{r.member.model})")
            print(_conf_bar(r.confidence))
            if r.error:
                print(f"  ✗ ERROR: {r.error}")
            else:
                for line in r.text.splitlines():
                    print(f"  {line}")

    print(f"\n{hr}")
    print(f"⚖  SYNTHESIS  (judge: {result.judge.name})")
    print(hr)
    # synthesis was already streamed live; just reprint if show_individual is True
    # caller decides whether to reprint or not (see cli.py)
    print(hr)
