"""Ollama prompt and generation helpers."""

from __future__ import annotations

import json
import re
import sys
import urllib.error
import urllib.request


OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "llama3.2:3b"


def build_prompt(title: str, question: str, evidence: list[str]) -> str:
    numbered_evidence = "\n\n".join(
        f"[{idx}] {chunk}" for idx, chunk in enumerate(evidence, start=1)
    )
    return (
        "You are answering a question about one NLP paper.\n"
        "Use only the evidence below. Do not use outside knowledge.\n"
        "Return only the final concise answer, without bullets or explanations.\n\n"
        f"Paper title: {title}\n"
        f"Question: {question}\n\n"
        f"Evidence:\n{numbered_evidence}\n\n"
        "Answer:"
    )


def fallback_answer(evidence: list[str], max_chars: int = 300) -> str:
    source = evidence[0].strip() if evidence else ""
    if not source:
        return "No answer found in the provided evidence."
    sentence_match = re.search(r"^(.+?[.!?])(?:\s|$)", source)
    answer = sentence_match.group(1) if sentence_match else source
    answer = re.sub(r"\s+", " ", answer).strip()
    if len(answer) <= max_chars:
        return answer
    truncated = answer[:max_chars].strip()
    word_boundary = truncated.rsplit(" ", 1)[0] if " " in truncated else truncated
    return (word_boundary or truncated).strip()


def normalize_answer(text: str) -> str:
    cleaned = re.sub(r"\s+", " ", text).strip()
    return re.sub(
        r"^(?:final\s+answer|answer)\s*(?::|-)\s*",
        "",
        cleaned,
        count=1,
        flags=re.IGNORECASE,
    ).strip()


def answer_with_ollama(
    title: str,
    question: str,
    evidence: list[str],
    model: str = OLLAMA_MODEL,
    url: str = OLLAMA_URL,
    timeout_seconds: int = 120,
) -> str:
    prompt = build_prompt(title, question, evidence)
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.1,
            "top_p": 0.9,
            "num_predict": 128,
        },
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
        payload = json.loads(body)
        response_text = payload.get("response", "") if isinstance(payload, dict) else ""
        answer = normalize_answer(response_text if isinstance(response_text, str) else "")
        return answer if answer else fallback_answer(evidence)
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
        print(f"[warn] LLM call failed ({exc}); using first evidence sentence as answer", file=sys.stderr)
        return fallback_answer(evidence)
