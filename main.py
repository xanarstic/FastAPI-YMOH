"""FastAPI backend for 'You're My Only Heart' using Groq (openai/gpt-oss-120b)."""

import json
import os
import re
from collections import defaultdict
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from groq import APIConnectionError, APIStatusError, APITimeoutError, Groq, RateLimitError
from pydantic import BaseModel, Field

from prompts import build_system_prompt

load_dotenv()

GROQ_MODEL = "openai/gpt-oss-120b"
MAX_HISTORY_EXCHANGES = 20  # 20 user+assistant pairs per session_id

app = FastAPI(title="You're My Only Heart Backend", version="2.0.0")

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


class ChatRequest(BaseModel):
    message: str
    session_id: str = "default"
    day: int = 1
    messages_left: int = 10
    completed_objectives: list[str] = Field(default_factory=list)
    context: Optional[NarrativeContext] = None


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


def _get_groq_client() -> Groq:
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise HTTPException(
            status_code=500,
            detail="GROQ_API_KEY is not configured in environment / .env",
        )
    return Groq(api_key=api_key)


def _extract_json_object(raw_text: str) -> dict:
    """Parse JSON safely, stripping markdown fences if the model included any."""
    text = (raw_text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text).strip()
    return json.loads(text)


def _clamp_int(val: object, default: int = 50) -> int:
    try:
        return max(0, min(100, int(val)))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default


# ---------- Endpoints ----------

@app.get("/")
def root() -> dict[str, str]:
    return {"status": "ok", "service": "youre-my-only-heart-backend"}


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "healthy", "model": GROQ_MODEL}


@app.post("/reset_all")
def reset_all() -> dict[str, str]:
    session_histories.clear()
    return {"status": "cleared"}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    player_message = (req.message or "").strip()
    if not player_message:
        raise HTTPException(status_code=400, detail="message must not be empty")

    session_id = (req.session_id or "default").strip() or "default"
    system_prompt = build_system_prompt(req.day, req.messages_left, req.context)

    history = session_histories[session_id]
    recent_history = history[-(MAX_HISTORY_EXCHANGES * 2) :]

    messages = [
        {"role": "system", "content": system_prompt},
        *recent_history,
        {"role": "user", "content": player_message},
    ]

    client = _get_groq_client()

    try:
        completion = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=messages,
            temperature=0.4,
            max_completion_tokens=650,
            reasoning_effort="low",
            response_format={"type": "json_object"},
        )
    except RateLimitError as exc:
        raise HTTPException(status_code=429, detail=f"Groq rate limit: {exc}") from exc
    except (APITimeoutError, APIConnectionError) as exc:
        raise HTTPException(status_code=504, detail=f"Groq connection/timeout: {exc}") from exc
    except APIStatusError as exc:
        status = exc.status_code if 400 <= exc.status_code < 600 else 502
        raise HTTPException(status_code=status, detail=f"Groq API error: {exc}") from exc

    raw_content = (completion.choices[0].message.content or "").strip()

    open_ids = {
        obj.id for obj in (req.context.open_objectives if req.context else []) if obj.id
    }

    try:
        parsed = _extract_json_object(raw_content)
    except (json.JSONDecodeError, ValueError):
        parsed = {"reply": raw_content}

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

    # Save turn to session history
    history.append({"role": "user", "content": player_message})
    history.append({"role": "assistant", "content": reply_text})
    if len(history) > MAX_HISTORY_EXCHANGES * 2:
        session_histories[session_id] = history[-(MAX_HISTORY_EXCHANGES * 2) :]

    return ChatResponse(
        reply=reply_text,
        objectives_hit=valid_hits,
        analysis=analysis,
        emotion=emotion,
        memory_saved=memory_saved,
        current_day=req.day,
    )
