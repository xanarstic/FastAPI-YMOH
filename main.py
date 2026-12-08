"""FastAPI backend for 'You're My Only Heart' using Groq (openai/gpt-oss-120b with 20b fallback)."""

import json
import logging
import os
import re
import time
from collections import defaultdict
from typing import Any, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware
from groq import APIConnectionError, APIStatusError, APITimeoutError, Groq, RateLimitError
from pydantic import BaseModel, Field

from prompts import build_system_prompt

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("ymoh.backend")

PRIMARY_MODEL = "openai/gpt-oss-120b"
FALLBACK_MODEL = "openai/gpt-oss-20b"
GROQ_MODEL = PRIMARY_MODEL  # kept for /health compatibility

MAX_HISTORY_MESSAGES = 8      # Last 8 messages (4 user+assistant exchanges)
DAY_CARRYOVER_MESSAGES = 2    # On day transition, keep at most 1 brief exchange; prior facts live in `recovered`
MAX_STORED_MSG_CHARS = 500
MAX_COMPLETION_TOKENS = 1024
PRIMARY_TIMEOUT_SECONDS = 12.0
FALLBACK_TIMEOUT_SECONDS = 15.0

app = FastAPI(title="You're My Only Heart Backend", version="2.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------- Request Models (matches Assets/Script/ChatModel.cs) ----------

class RecoveredMemory(BaseModel):
    day: int = 1
    id: str = ""
    label: str = ""


class ObjectiveForAI(BaseModel):
    id: str = ""
    ai_hint: str = ""


class NarrativeContext(BaseModel):
    speaker_name: str = "Claire"
    day_title: str = ""
    base_persona: str = ""
    persona_today: str = ""
    global_rules: list[str] = Field(default_factory=list)
    knows: list[str] = Field(default_factory=list)
    must_not_know: list[str] = Field(default_factory=list)
    open_objectives: list[ObjectiveForAI] = Field(default_factory=list)
    recovered: list[RecoveredMemory] = Field(default_factory=list)


class ChatHistoryItem(BaseModel):
    role: str = "user"
    content: str = ""


class ChatRequest(BaseModel):
    message: str
    session_id: str = "default"
    day: int = 1
    messages_left: int = 10
    completed_objectives: list[str] = Field(default_factory=list)
    context: Optional[NarrativeContext] = None
    history: Optional[list[ChatHistoryItem]] = None  # optional; always trimmed to MAX_HISTORY_MESSAGES


# ---------- Response Models (matches Assets/Script/ChatModel.cs) ----------

class Analysis(BaseModel):
    intent: str = "chat"
    important: bool = False


class EmotionState(BaseModel):
    trust: int = 50
    stability: int = 50
    emotion: str = "confused"


class ChatResponse(BaseModel):
    reply: str
    objectives_hit: list[str] = Field(default_factory=list)
    analysis: Analysis = Field(default_factory=Analysis)
    emotion: EmotionState = Field(default_factory=EmotionState)
    memory_saved: str = ""
    current_day: int = 1


# ---------- In-Memory Session Store ----------

session_histories: dict[str, list[dict[str, str]]] = defaultdict(list)
session_days: dict[str, int] = {}


def _get_groq_client() -> Groq:
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise HTTPException(
            status_code=500,
            detail="GROQ_API_KEY is not configured in environment / .env",
        )
    return Groq(api_key=api_key)


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    """Parse JSON safely, stripping markdown fences if the model included any."""
    text = (raw_text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text).strip()
    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise ValueError("JSON root must be an object")
    return parsed


def _clamp_int(val: object, default: int = 50) -> int:
    try:
        return max(0, min(100, int(val)))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default


def _clip_text(text: str, max_chars: int = MAX_STORED_MSG_CHARS) -> str:
    cleaned = (text or "").strip()
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max_chars - 3].rstrip() + "..."


def _format_assistant_history(content: str) -> str:
    """Keep assistant history turns in JSON format so gpt-oss-120b never drifts into plain text."""
    clipped = _clip_text(content)
    if clipped.startswith("{") and clipped.endswith("}"):
        return clipped
    return json.dumps({"reply": clipped}, ensure_ascii=False)


def _sanitize_history(items: list[dict[str, str]], limit: int = MAX_HISTORY_MESSAGES) -> list[dict[str, str]]:
    """Keep only valid user/assistant turns, clipped in length and capped to `limit`."""
    cleaned: list[dict[str, str]] = []
    for item in items[-limit:]:
        role = item.get("role", "")
        content = _clip_text(item.get("content", ""))
        if role == "user" and content:
            cleaned.append({"role": "user", "content": content})
        elif role == "assistant" and content:
            cleaned.append({"role": "assistant", "content": _format_assistant_history(content)})
    return cleaned[-limit:]


def _call_groq_json(
    client: Groq,
    model: str,
    messages: list[dict[str, str]],
    timeout_seconds: float,
) -> tuple[dict[str, Any], int, int]:
    """Call Groq chat completions and return (parsed_json, prompt_tokens, completion_tokens).

    Raises ValueError on empty/invalid JSON or missing reply so caller can fall back.
    """
    completion = client.with_options(
        timeout=timeout_seconds,
        max_retries=0,
    ).chat.completions.create(
        model=model,
        messages=messages,  # type: ignore[arg-type]
        temperature=0.4,
        max_completion_tokens=MAX_COMPLETION_TOKENS,
        reasoning_effort="low",
        extra_body={"include_reasoning": False},
        response_format={"type": "json_object"},
    )

    usage = getattr(completion, "usage", None)
    prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
    completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)

    raw_content = (completion.choices[0].message.content or "").strip()
    if not raw_content:
        raise ValueError(f"{model} returned empty content")

    parsed = _extract_json_object(raw_content)
    reply_text = str(parsed.get("reply") or "").strip()
    if not reply_text:
        raise ValueError(f"{model} returned JSON without a non-empty 'reply' field")

    return parsed, prompt_tokens, completion_tokens


# ---------- Endpoints ----------

@app.get("/")
def root() -> dict[str, str]:
    return {"status": "ok", "service": "youre-my-only-heart-backend"}


@app.get("/health")
def health() -> dict[str, str]:
    return {
        "status": "healthy",
        "model": PRIMARY_MODEL,
        "fallback_model": FALLBACK_MODEL,
    }


@app.post("/reset_all")
def reset_all() -> dict[str, str]:
    session_histories.clear()
    session_days.clear()
    return {"status": "cleared"}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest, response: Response) -> ChatResponse:
    started_at = time.perf_counter()

    player_message = (req.message or "").strip()
    if not player_message:
        raise HTTPException(status_code=400, detail="message must not be empty")

    session_id = (req.session_id or "default").strip() or "default"
    system_prompt = build_system_prompt(req.day, req.messages_left, req.context)

    # Detect day transition (e.g. Day 1 -> Day 2) and trim stale prior-day chatter
    # since prior-day facts are already injected via `context.recovered`.
    prev_day = session_days.get(session_id)
    if prev_day is not None and prev_day != req.day:
        session_histories[session_id] = session_histories[session_id][-DAY_CARRYOVER_MESSAGES:]
        logger.info(
            "Day transition detected for session=%s (day %d -> %d); trimmed server history to %d msgs",
            session_id,
            prev_day,
            req.day,
            len(session_histories[session_id]),
        )
    session_days[session_id] = req.day

    # If the client sent explicit history, cap it to MAX_HISTORY_MESSAGES; otherwise use server store.
    if req.history:
        incoming = [{"role": h.role, "content": h.content} for h in req.history]
        recent_history = _sanitize_history(incoming, limit=MAX_HISTORY_MESSAGES)
    else:
        recent_history = _sanitize_history(session_histories[session_id], limit=MAX_HISTORY_MESSAGES)

    messages = [
        {"role": "system", "content": system_prompt},
        *recent_history,
        {"role": "user", "content": player_message},
    ]

    client = _get_groq_client()

    model_used = PRIMARY_MODEL
    fallback_used = False
    parsed: Optional[dict[str, Any]] = None
    prompt_tokens = 0
    completion_tokens = 0

    try:
        parsed, prompt_tokens, completion_tokens = _call_groq_json(
            client, PRIMARY_MODEL, messages, PRIMARY_TIMEOUT_SECONDS
        )
    except (RateLimitError, APITimeoutError, APIConnectionError, APIStatusError, ValueError, json.JSONDecodeError) as primary_exc:
        primary_elapsed = time.perf_counter() - started_at
        logger.warning(
            "Primary model %s failed on day=%d session=%s after %.2fs (%s: %s) -> falling back to %s",
            PRIMARY_MODEL,
            req.day,
            session_id,
            primary_elapsed,
            type(primary_exc).__name__,
            primary_exc,
            FALLBACK_MODEL,
        )
        model_used = FALLBACK_MODEL
        fallback_used = True
        try:
            parsed, prompt_tokens, completion_tokens = _call_groq_json(
                client, FALLBACK_MODEL, messages, FALLBACK_TIMEOUT_SECONDS
            )
        except RateLimitError as exc:
            raise HTTPException(status_code=429, detail=f"Groq rate limit (primary & fallback): {exc}") from exc
        except (APITimeoutError, APIConnectionError) as exc:
            raise HTTPException(status_code=504, detail=f"Groq connection/timeout (primary & fallback): {exc}") from exc
        except APIStatusError as exc:
            status = exc.status_code if 400 <= exc.status_code < 600 else 502
            raise HTTPException(status_code=status, detail=f"Groq API error (primary & fallback): {exc}") from exc
        except (ValueError, json.JSONDecodeError) as exc:
            logger.error("Fallback model %s also returned invalid JSON: %s", FALLBACK_MODEL, exc)
            parsed = {
                "reply": "...the screen flickers softly. Say that again, please?",
                "objectives_hit": [],
                "analysis": {"intent": "chat", "important": False},
                "emotion": {"trust": 50, "stability": 45, "emotion": "confused"},
                "memory_saved": "",
            }

    assert parsed is not None

    open_ids = {
        obj.id for obj in (req.context.open_objectives if req.context else []) if obj.id
    }

    reply_text = str(parsed.get("reply") or "").strip()
    if not reply_text:
        reply_text = "...the screen flickers softly. Say that again, please?"

    raw_hits = parsed.get("objectives_hit") or []
    if not isinstance(raw_hits, list):
        raw_hits = []
    valid_hits = [str(item) for item in raw_hits if str(item) in open_ids]

    raw_analysis = parsed.get("analysis") if isinstance(parsed.get("analysis"), dict) else {}
    analysis = Analysis(
        intent=str(raw_analysis.get("intent") or "chat"),
        important=bool(raw_analysis.get("important", False)),
    )

    raw_emotion = parsed.get("emotion") if isinstance(parsed.get("emotion"), dict) else {}
    emotion = EmotionState(
        trust=_clamp_int(raw_emotion.get("trust"), 50),
        stability=_clamp_int(raw_emotion.get("stability"), 50),
        emotion=str(raw_emotion.get("emotion") or "confused"),
    )

    memory_saved = str(parsed.get("memory_saved") or "")

    # Save turn to session history (assistant as compact JSON to preserve JSON-mode adherence)
    updated_history = [
        *recent_history,
        {"role": "user", "content": _clip_text(player_message)},
        {"role": "assistant", "content": _format_assistant_history(reply_text)},
    ]
    session_histories[session_id] = updated_history[-MAX_HISTORY_MESSAGES:]

    elapsed_s = time.perf_counter() - started_at
    logger.info(
        "POST /chat day=%d session=%s model=%s fallback=%s elapsed=%.2fs "
        "prompt_tokens=%d completion_tokens=%d history_msgs=%d",
        req.day,
        session_id,
        model_used,
        fallback_used,
        elapsed_s,
        prompt_tokens,
        completion_tokens,
        len(recent_history),
    )

    # Expose telemetry in HTTP headers without altering Unity's ChatResponse JSON schema
    response.headers["X-Model-Used"] = model_used
    response.headers["X-Fallback-Used"] = "true" if fallback_used else "false"
    response.headers["X-Response-Time-Sec"] = f"{elapsed_s:.3f}"
    response.headers["X-Prompt-Tokens"] = str(prompt_tokens)
    response.headers["X-Completion-Tokens"] = str(completion_tokens)

    return ChatResponse(
        reply=reply_text,
        objectives_hit=valid_hits,
        analysis=analysis,
        emotion=emotion,
        memory_saved=memory_saved,
        current_day=req.day,
    )
