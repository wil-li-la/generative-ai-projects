"""Multi-query expansion via Ollama.

One LLM call per question produces up to 2 paraphrases. Any failure
(bad JSON, network, timeout) degrades gracefully to `[question]`.
"""
from __future__ import annotations

import json
import re
import sys
import urllib.error
import urllib.request

OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "llama3.2:3b"
NUM_PARAPHRASES = 2


def _build_prompt(question: str) -> str:
    return (
        "You are rewriting a question about an NLP paper to help a retrieval "
        "system. Output a JSON array of exactly 2 paraphrases that preserve "
        "the original meaning but vary wording and focus on different salient "
        "terms. Return ONLY the JSON array.\n\n"
        f"Question: {question}\n\nJSON:"
    )


def _parse_paraphrases(text: str) -> list[str]:
    """Best-effort extraction of a JSON string-array from model output."""
    if not isinstance(text, str):
        return []
    match = re.search(r"\[[^\[\]]*\]", text, flags=re.DOTALL)
    if not match:
        return []
    try:
        raw = json.loads(match.group(0))
    except json.JSONDecodeError:
        # If direct parsing fails, try extracting quoted strings as fallback
        raw_str = match.group(0)
        strings = re.findall(r'"([^"]*)"', raw_str)
        return [s.strip() for s in strings if s.strip()]
    if not isinstance(raw, list):
        return []
    return [item.strip() for item in raw if isinstance(item, str) and item.strip()]


def expand_query(
    question: str,
    *,
    model: str = OLLAMA_MODEL,
    url: str = OLLAMA_URL,
    timeout_seconds: int = 60,
) -> list[str]:
    """Return `[original, paraphrase_1, paraphrase_2]` with graceful fallback."""
    variants: list[str] = [question]
    if not question.strip():
        return variants

    payload = {
        "model": model,
        "prompt": _build_prompt(question),
        "stream": False,
        "options": {"temperature": 0.3, "num_predict": 160},
    }
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
            body = response.read().decode("utf-8")
        response_text = json.loads(body).get("response", "")
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
        print(f"[warn] query expansion failed ({exc}); using the original question only", file=sys.stderr)
        return variants

    for paraphrase in _parse_paraphrases(response_text)[:NUM_PARAPHRASES]:
        if paraphrase and paraphrase not in variants:
            variants.append(paraphrase)
    return variants
