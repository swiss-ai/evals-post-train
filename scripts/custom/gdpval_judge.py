"""Pairwise LLM-as-judge helpers for scripts/custom/run_gdpval.sh.

Supports either an explicit OpenAI-compatible judge endpoint (GDPVAL_JUDGE_BASE_URL +
GDPVAL_JUDGE_MODEL + GDPVAL_JUDGE_API_KEY, e.g. a self-hosted vLLM server or CSCS gateway)
or the 3-provider cloud judge panel (GDPVAL_JUDGE_{OPENAI,GOOGLE,ANTHROPIC}_API_KEY).
"""

from __future__ import annotations

import os
import re
from typing import Mapping, Optional

# Strip inline reasoning blocks (DeepSeek/Qwen <think>, Apertus <|inner_prefix|>, Harmony
# analysis channel) so a thinking judge discussing "WINNER: A" inside its trace does not
# fool verdict parsing.
_REASONING_BLOCK_RE = re.compile(
    r"<think>.*?</think>"
    r"|<\|inner_prefix\|>.*?<\|inner_suffix\|>"
    r"|<\|channel\|>analysis<\|message\|>.*?<\|end\|>",
    re.DOTALL,
)
_UNCLOSED_REASONING_RE = re.compile(
    r"<think>.*$|<\|inner_prefix\|>.*$|<\|channel\|>analysis<\|message\|>.*$",
    re.DOTALL,
)
_VERDICT_RE = re.compile(r"\bWINNER\s*:\s*(A|B|TIE)\b", re.IGNORECASE)

JUDGE_PROMPT = """You are comparing two deliverables produced for the same real-world \
work task. Judge which one better satisfies the task, considering correctness, \
completeness, and professional quality. Ties are allowed when neither is clearly better.

[TASK]
{prompt}

[DELIVERABLE A]
{a}

[DELIVERABLE B]
{b}

Reply with exactly one line: "WINNER: A", "WINNER: B", or "WINNER: TIE"."""


def normalize_base_url(url: str) -> str:
    """Normalize an OpenAI-compatible base URL to end in /v1 (no trailing slash)."""
    stripped = url.rstrip("/")
    return stripped if stripped.endswith("/v1") else f"{stripped}/v1"


def strip_reasoning(text: str) -> str:
    """Remove inline reasoning blocks from a model reply before verdict parsing."""
    cleaned = _REASONING_BLOCK_RE.sub("", text)
    cleaned = _UNCLOSED_REASONING_RE.sub("", cleaned)
    return cleaned.strip()


def parse_verdict(verdict: str, candidate_is_a: bool) -> str:
    """Parse a judge reply into 'win', 'loss', 'tie', or 'unparsed'.

    Strips inline reasoning first and takes the last explicit WINNER: A/B/TIE marker.
    """
    cleaned = strip_reasoning(verdict)
    matches = _VERDICT_RE.findall(cleaned)
    if not matches:
        return "unparsed"
    winner = matches[-1].upper()
    if winner == "A":
        return "win" if candidate_is_a else "loss"
    if winner == "B":
        return "loss" if candidate_is_a else "win"
    return "tie"


def judge_pool(environ: Optional[Mapping[str, str]] = None) -> list[tuple[str, str, str, Optional[str]]]:
    """Return configured judge specs as (provider, model, api_key, base_url).

    When GDPVAL_JUDGE_BASE_URL is set, use only that explicit OpenAI-compatible judge endpoint
    so suite/self-hosted runs are reproducible and never accidentally route tasks to ambient
    cloud API keys in the environment.
    """
    env = os.environ if environ is None else environ
    base_url = (env.get("GDPVAL_JUDGE_BASE_URL") or "").strip()
    if base_url:
        model = (env.get("GDPVAL_JUDGE_MODEL") or "").strip()
        if not model:
            raise ValueError("GDPVAL_JUDGE_BASE_URL requires GDPVAL_JUDGE_MODEL (--judge-model)")
        key = env.get("GDPVAL_JUDGE_API_KEY") or env.get("JUDGE_API_KEY") or "local"
        return [("openai_compat", model, key, normalize_base_url(base_url))]

    pool: list[tuple[str, str, str, Optional[str]]] = []
    for provider, default_model in (
        ("openai", "gpt-5.5"),
        ("google", "gemini-3.1-pro-preview"),
        ("anthropic", "claude-opus-4-8"),
    ):
        model = env.get(f"GDPVAL_JUDGE_{provider.upper()}_MODEL", default_model)
        key = env.get(f"GDPVAL_JUDGE_{provider.upper()}_API_KEY")
        if key:
            pool.append((provider, model, key, None))
    return pool


async def call_judge(provider: str, model: str, key: str, prompt: str, base_url: Optional[str] = None) -> str:
    """Invoke a configured judge provider and return its raw text response."""
    if provider == "openai_compat":
        from openai import AsyncOpenAI

        async with AsyncOpenAI(api_key=key, base_url=base_url) as client:
            resp = await client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
            )
            return resp.choices[0].message.content or ""
    if provider == "openai":
        from openai import AsyncOpenAI

        async with AsyncOpenAI(api_key=key) as client:
            resp = await client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
            )
            return resp.choices[0].message.content or ""
    if provider == "google":
        from google import genai

        resp = await genai.Client(api_key=key).aio.models.generate_content(model=model, contents=prompt)
        return resp.text or ""
    if provider == "anthropic":
        from anthropic import AsyncAnthropic

        async with AsyncAnthropic(api_key=key) as client:
            resp = await client.messages.create(
                model=model,
                max_tokens=1024,
                messages=[{"role": "user", "content": prompt}],
            )
            return "".join(b.text for b in resp.content if hasattr(b, "text"))
    raise ValueError(provider)
