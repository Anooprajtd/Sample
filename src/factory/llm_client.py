import json
import random
import re
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from openai import OpenAI, RateLimitError, APITimeoutError, APIConnectionError, APIStatusError
from .config import Settings

_SEMAPHORE_LOCK = threading.Lock()
_GLOBAL_SEMAPHORE: threading.BoundedSemaphore | None = None

def _get_semaphore(max_concurrency: int) -> threading.BoundedSemaphore:
    global _GLOBAL_SEMAPHORE
    with _SEMAPHORE_LOCK:
        if _GLOBAL_SEMAPHORE is None:
            _GLOBAL_SEMAPHORE = threading.BoundedSemaphore(max(1, max_concurrency))
        return _GLOBAL_SEMAPHORE

def _update_token_usage(
    run_dir: Path | None,
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    budget: int
) -> None:
    if run_dir is None:
        return
    run_dir.mkdir(parents=True, exist_ok=True)
    usage_file = run_dir / "token_usage.json"
    data = {
        "total_prompt_tokens": 0,
        "total_completion_tokens": 0,
        "total_tokens": 0,
        "story_token_budget": budget,
        "calls": []
    }
    if usage_file.exists():
        try:
            data = json.loads(usage_file.read_text(encoding="utf-8"))
        except Exception:
            pass

    total_call = prompt_tokens + completion_tokens
    data["total_prompt_tokens"] = data.get("total_prompt_tokens", 0) + prompt_tokens
    data["total_completion_tokens"] = data.get("total_completion_tokens", 0) + completion_tokens
    data["total_tokens"] = data.get("total_tokens", 0) + total_call
    data["story_token_budget"] = budget
    data.setdefault("calls", []).append({
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "model": model,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_call
    })
    usage_file.write_text(json.dumps(data, indent=2), encoding="utf-8")

def _check_budget(run_dir: Path | None, budget: int) -> None:
    if run_dir is None or budget <= 0:
        return
    usage_file = run_dir / "token_usage.json"
    if not usage_file.exists():
        return
    try:
        data = json.loads(usage_file.read_text(encoding="utf-8"))
        used = data.get("total_tokens", 0)
        if used >= budget:
            raise RuntimeError(f"Story token budget exceeded ({used} / {budget} tokens). Halting LLM calls.")
    except RuntimeError:
        raise
    except Exception:
        pass

def extract_and_parse_json(raw: str) -> dict:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", (raw or "").strip(), flags=re.MULTILINE).strip()
    first_brace = cleaned.find("{")
    last_brace = cleaned.rfind("}")
    if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
        cleaned = cleaned[first_brace:last_brace + 1]
    return json.loads(cleaned)

def call_llm_chat(
    settings: Settings,
    model: str,
    system_prompt: str,
    user_prompt: str,
    extra_messages: list[dict] | None = None,
    temperature: float = 0.0,
    max_retries: int = 4,
    run_dir: Path | None = None
) -> str:
    _check_budget(run_dir, settings.story_token_budget)
    sem = _get_semaphore(settings.llm_max_concurrency)
    client = OpenAI(base_url=settings.llm_base_url, api_key=settings.llm_api_key)

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    if extra_messages:
        messages.extend(extra_messages)

    last_err: Exception | None = None
    with sem:
        for attempt in range(max_retries + 1):
            try:
                resp = client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=temperature
                )
                content = resp.choices[0].message.content or ""
                usage = getattr(resp, "usage", None)
                p_tok = getattr(usage, "prompt_tokens", 0) or int(len(system_prompt + user_prompt) / 3.5)
                c_tok = getattr(usage, "completion_tokens", 0) or int(len(content) / 3.5)
                _update_token_usage(run_dir, model, p_tok, c_tok, settings.story_token_budget)
                return content
            except (RateLimitError, APITimeoutError, APIConnectionError) as e:
                last_err = e
            except APIStatusError as e:
                if e.status_code not in {429, 500, 502, 503, 504}:
                    raise
                last_err = e

            if attempt < max_retries:
                backoff = (2 ** attempt) + random.uniform(0.25, 1.25)
                time.sleep(backoff)

    raise RuntimeError(f"LLM call failed after {max_retries + 1} attempts: {last_err}")

def call_llm_json(
    settings: Settings,
    model: str,
    system_prompt: str,
    user_prompt: str,
    extra_messages: list[dict] | None = None,
    schema_retries: int = 2,
    run_dir: Path | None = None
) -> dict:
    """Calls LLM and enforces valid JSON output with bounded repair retries if output was truncated."""
    curr_extra = list(extra_messages or [])
    last_raw = ""
    last_exc: Exception | None = None

    for attempt in range(schema_retries + 1):
        raw = call_llm_chat(
            settings,
            model,
            system_prompt,
            user_prompt,
            extra_messages=curr_extra,
            temperature=0.0,
            run_dir=run_dir
        )
        last_raw = raw
        try:
            return extract_and_parse_json(raw)
        except Exception as e:
            last_exc = e
            curr_extra = list(extra_messages or []) + [
                {"role": "assistant", "content": raw[-2000:]},
                {
                    "role": "user",
                    "content": (
                        f"Your previous JSON output failed to parse ({e})—likely truncated due to length. "
                        "Return ONLY a compact, complete, valid JSON object matching the schema. "
                        "Keep descriptions brief (1 short sentence) and limit total scenarios to at most 6-7."
                    ),
                },
            ]

    raise RuntimeError(f"Failed to obtain valid JSON after {schema_retries + 1} tries ({last_exc}). Tail: {last_raw[-300:]}")
