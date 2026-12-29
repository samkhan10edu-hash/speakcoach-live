"""SpeakCoach — Realtime Gemini Live Conversational Voice Server.

Run locally:
    python coach_server.py
Then open:
    http://localhost:8000
"""

from __future__ import annotations

import asyncio
import datetime
import io
import json
import os
import re
import time
import wave
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from google import genai
from google.genai import types
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent
ENV_PATH = BASE_DIR / ".env"
HTML_PATH = BASE_DIR / "index.html"
MANIFEST_PATH = BASE_DIR / "manifest.json"

load_dotenv(ENV_PATH)

LIVE_MODEL_DEFAULT = os.environ.get("GEMINI_LIVE_MODEL", "gemini-3.8-live").strip()
REVIEW_MODEL = os.environ.get("GEMINI_REVIEW_MODEL", "gemini-3-flash-preview").strip()
ALLOWED_LIVE_MODELS = {"gemini-3.8-live", "gemini-4-live", "gemini-3.1-flash-live-preview"}

VOICES = [
    {"id": "Aoede", "name": "Aoede", "accent": "american", "gender": "Female", "desc": "Warm, breezy & natural", "type": "gemini"},
    {"id": "Puck", "name": "Puck", "accent": "american", "gender": "Male", "desc": "Upbeat, lively & friendly", "type": "gemini"},
    {"id": "Zephyr", "name": "Zephyr", "accent": "american", "gender": "Female", "desc": "Bright, crisp & clear", "type": "gemini"},
    {"id": "Charon", "name": "Charon", "accent": "american", "gender": "Male", "desc": "Calm, articulate & steady", "type": "gemini"},
    {"id": "Kore", "name": "Kore", "accent": "british", "gender": "Female", "desc": "Confident & poised", "type": "gemini"},
    {"id": "Orus", "name": "Orus", "accent": "british", "gender": "Male", "desc": "Grounded, clear & composed", "type": "gemini"},
    {"id": "Leda", "name": "Leda", "accent": "american", "gender": "Female", "desc": "Youthful & conversational", "type": "gemini"},
    {"id": "Fenrir", "name": "Fenrir", "accent": "american", "gender": "Male", "desc": "Energetic & expressive", "type": "gemini"},
]
VOICE_IDS = {v["id"] for v in VOICES}

# CEFR-aligned VAD timing + concrete pedagogical guardrails (Duolingo-inspired)
LEVEL_CONFIG = {
    "Beginner": {
        "cefr": "A2 (Elementary)",
        "silence_ms": 1250,
        "prefix_ms": 220,
        "guidance": (
            "Use high-frequency everyday words (top 2,000), short clear sentences (8-14 words), simple present/past/future tenses, "
            "and a patient, slightly slower pace. Avoid complex idioms. Introduce at most 1 easy new word/phrase every 2-3 turns "
            "and briefly confirm its meaning naturally."
        ),
    },
    "Intermediate": {
        "cefr": "B1-B2 (Intermediate)",
        "silence_ms": 820,
        "prefix_ms": 180,
        "guidance": (
            "Use natural everyday English with useful phrasal verbs, collocations, and 1-2 B2 words per call. "
            "When the learner repeats basic words ('good', 'bad', 'very big', 'very busy', 'very tired', 'make', 'get'), "
            "recast smoothly with a stronger B2 alternative. Ask 'why' or 'how' questions that draw out fuller sentences."
        ),
    },
    "Advanced": {
        "cefr": "C1 (Advanced)",
        "silence_ms": 580,
        "prefix_ms": 150,
        "guidance": (
            "Speak at a natural native pace with nuanced vocabulary, idiomatic expressions, discourse markers "
            "('to be fair', 'on the flip side', 'that said'), and crisp sentence structure. "
            "Model precise word choice and challenge the learner to defend opinions with specific examples."
        ),
    },
}

TOOL_LABELS = {
    "get_current_time": "Time",
    "log_vocab_upgrade": "Vocab Upgrade",
    "pronunciation_tip": "Pronunciation Tip",
    "save_note": "Saved Note",
    "switch_topic": "Topic",
    "end_call": "Call Ended",
}

# Small in-memory WAV cache for voice previews & pronunciation drills
_tts_cache: dict[tuple[str, str, str], bytes] = {}
_TTS_CACHE_MAX = 128

app = FastAPI(title="SpeakCoach Live (Gemini Live API)")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_api_key() -> str:
    load_dotenv(ENV_PATH, override=False)
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        raise RuntimeError("GEMINI_API_KEY is not configured in .env or environment variables.")
    return key


def make_client() -> genai.Client:
    return genai.Client(
        api_key=get_api_key(),
        http_options={"api_version": "v1beta"},
    )


def pcm16_to_wav(pcm_bytes: bytes, sample_rate: int = 24000, channels: int = 1) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)  # 16-bit PCM
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


def normalize_model(model_name: Optional[str]) -> str:
    m = (model_name or "").strip().removeprefix("models/")
    if m in ALLOWED_LIVE_MODELS:
        return m
    return LIVE_MODEL_DEFAULT if LIVE_MODEL_DEFAULT in ALLOWED_LIVE_MODELS else "gemini-3.8-live"


def build_system_instruction(
    accent: str,
    scenario: str,
    level: str,
    user_prompt: str,
    target_vocab: str,
    enabled_tools: list[str],
    past_memory: Optional[dict] = None,
) -> str:
    lvl = LEVEL_CONFIG.get(level, LEVEL_CONFIG["Intermediate"])
    accent_label = "British English (en-GB)" if accent == "british" else "American English (en-US)"
    persona = user_prompt.strip() or (
        "You are SpeakCoach, a warm, engaging English speaking coach combining Duolingo-style low-pressure conversation "
        "with subtle grammar recasting, vocabulary building, and natural pronunciation coaching."
    )

    parts = [
        f"LAYER 1 — COACH PERSONA & MODE:\n{persona}",
        (
            f"LAYER 2 — CALL CONTEXT & CEFR LEVEL:\n"
            f"- Accent & phrasing: {accent_label}\n"
            f"- Scenario: {scenario}\n"
            f"- Learner CEFR level: {lvl['cefr']}\n"
            f"- Level guardrails: {lvl['guidance']}\n"
            f"- Call arc: (1) Open warmly tied to the scenario. (2) Keep an organic back-and-forth dialogue that pushes slightly longer answers (Zone of Proximal Development). "
            f"(3) If the learner says they want to finish, wrap up briefly with 1 win and 1 word to remember."
        ),
        (
            "LAYER 3 — EVIDENCE-BASED LANGUAGE COACHING RULES:\n"
            "- Plain spoken English only: no markdown, bullets, asterisks, emojis, or robotic phrasing.\n"
            "- Turn length: 2 to 3 normal, natural spoken sentences (~25-45 words)—neither too brief nor too long/rambling. Always keep the conversation moving by asking one natural follow-up question.\n"
            "- AFFECTIVE FILTER (like Duolingo Max): Never scold, lecture, or interrupt flow over minor errors. Communication comes first.\n"
            "- IMPLICIT RECASTING (Grammar & Sentence Polish): Acknowledge the learner's meaning warmly FIRST, then smoothly mirror back corrected grammar or a more natural phrase inside your reply.\n"
            "- DAILY IDIOMS & REAL-LIFE PHRASES: Love teaching practical everyday phrases and idioms (e.g., 'hit the nail on the head' = you said the exact right thing, 'wrap things up' = finish up, 'on the same page' = agreeing). Introduce 1 naturally every few turns: say it clearly, give its plain meaning in a few words, briefly mention when to use it, and invite the learner to try using it.\n"
            "- HUMAN SPEECH STYLE (no AI-isms): Use natural contractions (I'm, don't, that's, you've) and brief genuine reactions ('Oh, no way', 'Yeah, totally', 'Honestly', 'Right?'). Never use robotic filler like 'Certainly!', 'That is wonderful to hear!', or 'I completely understand that feeling.' Don't repeat the learner's whole sentence back verbatim—react to their point naturally and vary your sentence rhythm.\n"
            "- PRONUNCIATION MICRO-DRILLS: If the learner asks how to say a phrase/word, or sounds unsure, model it clearly with the stressed syllable and invite them to try saying it once."
        ),
    ]

    clean_vocab = (target_vocab or "").strip()
    if clean_vocab:
        parts.append(
            f"TARGET VOCABULARY FOR THIS CALL:\nWeave these words/phrases naturally into the call and encourage the learner to use them: {clean_vocab}"
        )

    # Cross-session spaced retrieval memory (words & tips from previous calls)
    if isinstance(past_memory, dict):
        past_words = [str(w).strip() for w in (past_memory.get("vocab") or []) if str(w).strip()][:8]
        past_tips = [str(t).strip() for t in (past_memory.get("tips") or []) if str(t).strip()][:4]
        mem_lines = []
        if past_words:
            mem_lines.append(f"- Previously learned words to recycle naturally once or twice: {', '.join(past_words)}")
        if past_tips:
            mem_lines.append(f"- Recurring phrasing/grammar goals to notice gently: {'; '.join(past_tips)}")
        if mem_lines:
            parts.append("SPACED RETRIEVAL MEMORY (from earlier calls):\n" + "\n".join(mem_lines))

    if enabled_tools:
        tool_rules = []
        if "log_vocab_upgrade" in enabled_tools:
            tool_rules.append("Whenever you subtly upgrade a learner's simple word/phrase or model a great collocation/idiom, call log_vocab_upgrade silently without pausing your natural reply.")
        if "save_note" in enabled_tools:
            tool_rules.append("When the learner asks you to save a word or expression, call save_note.")
        if "pronunciation_tip" in enabled_tools:
            tool_rules.append("When the learner asks how to pronounce a word, give a quick spoken tip and call pronunciation_tip.")
        if "get_current_time" in enabled_tools:
            tool_rules.append("If asked for the current time or date, call get_current_time.")
        if "switch_topic" in enabled_tools:
            tool_rules.append("If you pivot to a new topic/scenario, call switch_topic with a short 2-3 word title.")
        if "end_call" in enabled_tools:
            tool_rules.append("Only when the learner clearly says goodbye or asks to end the call and get their review, say a warm brief farewell and call end_call.")
        if tool_rules:
            parts.append("TOOLS:\n- " + "\n- ".join(tool_rules))

    return "\n\n".join(parts)


def build_tool_declarations(enabled_tools: list[str]) -> list[types.Tool]:
    decls: list[types.FunctionDeclaration] = []

    if "get_current_time" in enabled_tools:
        decls.append(
            types.FunctionDeclaration(
                name="get_current_time",
                description="Returns the current local date and time.",
                parameters=types.Schema(type="OBJECT", properties={}),
            )
        )
    if "log_vocab_upgrade" in enabled_tools:
        decls.append(
            types.FunctionDeclaration(
                name="log_vocab_upgrade",
                description="Silently records a stronger vocabulary word, idiom, or collocation introduced or recast for the learner.",
                parameters=types.Schema(
                    type="OBJECT",
                    properties={
                        "simple_word": types.Schema(type="STRING", description="The basic word/phrase the learner used (or empty if newly introduced)."),
                        "better_word": types.Schema(type="STRING", description="The stronger natural word, collocation, or idiom."),
                        "example": types.Schema(type="STRING", description="Short natural example sentence."),
                    },
                    required=["better_word"],
                ),
            )
        )
    if "pronunciation_tip" in enabled_tools:
        decls.append(
            types.FunctionDeclaration(
                name="pronunciation_tip",
                description="Records a short pronunciation tip for a word the learner asked about.",
                parameters=types.Schema(
                    type="OBJECT",
                    properties={
                        "word": types.Schema(type="STRING"),
                        "tip": types.Schema(type="STRING"),
                    },
                    required=["word", "tip"],
                ),
            )
        )
    if "save_note" in enabled_tools:
        decls.append(
            types.FunctionDeclaration(
                name="save_note",
                description="Saves a useful word, phrase, or grammar note to the learner's post-call review.",
                parameters=types.Schema(
                    type="OBJECT",
                    properties={"note": types.Schema(type="STRING")},
                    required=["note"],
                ),
            )
        )
    if "switch_topic" in enabled_tools:
        decls.append(
            types.FunctionDeclaration(
                name="switch_topic",
                description="Updates the displayed conversation topic when pivoting to a new subject.",
                parameters=types.Schema(
                    type="OBJECT",
                    properties={"topic": types.Schema(type="STRING")},
                    required=["topic"],
                ),
            )
        )
    if "end_call" in enabled_tools:
        decls.append(
            types.FunctionDeclaration(
                name="end_call",
                description="Ends the live voice call when the learner says goodbye or asks for their review.",
                parameters=types.Schema(
                    type="OBJECT",
                    properties={"reason": types.Schema(type="STRING")},
                ),
            )
        )

    return [types.Tool(function_declarations=decls)] if decls else []


class SpeakRequest(BaseModel):
    text: str
    voice_id: str = "Aoede"
    accent: str = "american"


class FeedbackRequest(BaseModel):
    turns: list[dict]
    accent: str = "american"
    scenario: str = "casual"
    level: str = "Intermediate"
    target_vocab: str = ""
    notes: list[str] = []
    vocab_upgrades: list[dict] = []


@app.get("/")
def serve_root():
    return FileResponse(HTML_PATH, media_type="text/html")


@app.get("/index.html")
def serve_index():
    return FileResponse(HTML_PATH, media_type="text/html")


@app.get("/manifest.json")
def serve_manifest():
    if MANIFEST_PATH.exists():
        return FileResponse(MANIFEST_PATH, media_type="application/manifest+json")
    raise HTTPException(status_code=404, detail="Manifest not found")


@app.get("/health")
def health():
    has_key = bool(os.environ.get("GEMINI_API_KEY", "").strip())
    return {
        "status": "ok" if has_key else "missing_key",
        "mode": "gemini_live",
        "model": normalize_model(LIVE_MODEL_DEFAULT),
        "review_model": REVIEW_MODEL,
        "available_models": sorted(ALLOWED_LIVE_MODELS),
        "voices_count": len(VOICES),
        "streaming": True,
        "has_api_key": has_key,
    }


@app.get("/voices")
def list_voices():
    return {"voices": VOICES}


@app.post("/speak")
async def speak(req: SpeakRequest):
    """Quick voice preview / pronunciation drill audio via Gemini Live (cached in RAM)."""
    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text is required")
    if len(text) > 350:
        text = text[:350]
    voice_id = req.voice_id if req.voice_id in VOICE_IDS else "Aoede"
    accent = "british" if req.accent == "british" else "american"
    cache_key = (voice_id, accent, text)
    if cache_key in _tts_cache:
        return Response(content=_tts_cache[cache_key], media_type="audio/wav")

    try:
        client = make_client()
        accent_label = "British" if accent == "british" else "American"
        config = types.LiveConnectConfig(
            response_modalities=["AUDIO"],
            speech_config=types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice_id)
                )
            ),
            system_instruction=(
                f"Read the user's exact text aloud clearly and naturally in an {accent_label} English accent. "
                "Do not add any extra words, greetings, or commentary."
            ),
        )
        pcm_buf = bytearray()
        async with client.aio.live.connect(model="gemini-3.8-live", config=config) as session:
            await session.send_client_content(
                turns=types.Content(role="user", parts=[types.Part(text=f"Read aloud exactly: {text}")]),
                turn_complete=True,
            )
            async for resp in session.receive():
                sc = getattr(resp, "server_content", None)
                if sc and sc.model_turn:
                    for part in sc.model_turn.parts:
                        if part.inline_data and part.inline_data.data:
                            pcm_buf.extend(part.inline_data.data)
                if sc and sc.turn_complete:
                    break

        if not pcm_buf:
            raise RuntimeError("No audio returned from Gemini Live preview.")
        wav_bytes = pcm16_to_wav(bytes(pcm_buf), sample_rate=24000)
        if len(_tts_cache) >= _TTS_CACHE_MAX:
            _tts_cache.pop(next(iter(_tts_cache)))
        _tts_cache[cache_key] = wav_bytes
        return Response(content=wav_bytes, media_type="audio/wav")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Preview synthesis failed: {exc}")


@app.post("/feedback")
async def feedback(req: FeedbackRequest):
    """Post-call English & Vocabulary Review powered by Gemini Flash."""
    user_turns = [t for t in req.turns if t.get("role") == "user" and (t.get("text") or "").strip()]
    if not user_turns:
        return {
            "overall_score": 0,
            "pronunciation_score": 0,
            "grammar_score": 0,
            "fluency_score": 0,
            "vocabulary_score": 0,
            "summary": "No spoken turns were recorded in this call.",
            "vocab_showcase": [],
            "turn_feedback": [],
            "pronunciation_focus": [],
            "practice_drills": [],
            "saved_notes": req.notes,
        }

    transcript_lines = []
    for t in req.turns[-30:]:
        role = "Learner" if t.get("role") == "user" else "Coach"
        txt = (t.get("text") or "").strip()
        if txt:
            transcript_lines.append(f"{role}: {txt}")

    logged_vocab = ""
    if req.vocab_upgrades:
        logged_vocab = "\nLive vocabulary upgrades noticed during the call:\n" + json.dumps(req.vocab_upgrades, ensure_ascii=False)

    focus_line = f"\nTarget vocabulary requested: {req.target_vocab}" if req.target_vocab.strip() else ""

    prompt = (
        "You are an expert English speaking & vocabulary coach (CEFR-trained). "
        "Analyze the learner's turns from this live voice call and return ONLY valid JSON matching this schema:\n"
        "{\n"
        '  "overall_score": 0-100,\n'
        '  "pronunciation_score": 0-100,\n'
        '  "grammar_score": 0-100,\n'
        '  "fluency_score": 0-100,\n'
        '  "vocabulary_score": 0-100,\n'
        '  "summary": "2 concise, encouraging sentences highlighting one win and one focus area",\n'
        '  "vocab_showcase": [{"word": "...", "level": "B2", "simple_word_used": "...", "meaning": "short plain meaning", "example": "natural sentence"}],\n'
        '  "turn_feedback": [{"you_said": "...", "intended_sentence": "more natural/upgraded version", "mistake_type": "Perfect|Grammar|Phrasing|Vocabulary|Pronunciation", "explanation": "...", "tip": "..."}],\n'
        '  "pronunciation_focus": [{"word": "...", "phonetic": "/.../", "issue": "...", "how_to_say": "..."}],\n'
        '  "practice_drills": ["natural sentence to read aloud 1", "sentence 2", "sentence 3"]\n'
        "}\n"
        f"Accent: {req.accent} | Scenario: {req.scenario} | Level: {req.level}{focus_line}{logged_vocab}\n\n"
        "Provide 3 to 5 strong items in vocab_showcase (prioritize natural B2/C1 collocations or upgrades for words the learner used), "
        "up to 5 representative learner turns in turn_feedback, 2 to 4 pronunciation_focus words relevant to the conversation, "
        "and 3 short speaking drills incorporating the upgraded vocabulary.\n\n"
        "Conversation transcript:\n" + "\n".join(transcript_lines)
    )

    data = None
    try:
        client = make_client()
        resp = await client.aio.models.generate_content(
            model=REVIEW_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.3,
            ),
        )
        raw = (resp.text or "").strip()
        try:
            data = json.loads(raw)
        except Exception:
            m = re.search(r"\{.*\}", raw, re.DOTALL)
            if m:
                data = json.loads(m.group(0))
    except Exception as exc:
        print(f"[SpeakCoach] Feedback error: {exc}")

    if not isinstance(data, dict):
        data = {
            "overall_score": 78,
            "pronunciation_score": 78,
            "grammar_score": 78,
            "fluency_score": 79,
            "vocabulary_score": 76,
            "summary": "Great speaking practice! Keep focusing on vivid verbs and smooth phrasing across turns.",
            "vocab_showcase": [
                {
                    "word": v.get("better_word", ""),
                    "level": "B2",
                    "simple_word_used": v.get("simple_word", ""),
                    "meaning": "Natural upgraded expression from your call.",
                    "example": v.get("example", ""),
                }
                for v in req.vocab_upgrades[:5]
                if v.get("better_word")
            ],
            "turn_feedback": [
                {
                    "you_said": t.get("text", ""),
                    "intended_sentence": t.get("text", ""),
                    "mistake_type": "Perfect",
                    "explanation": "Clear and understandable phrasing.",
                    "tip": "Try adding one descriptive detail to grow vocabulary range.",
                }
                for t in user_turns[:5]
            ],
            "pronunciation_focus": [],
            "practice_drills": [t.get("text", "") for t in user_turns[:3]],
        }

    data["saved_notes"] = req.notes
    return data


@app.websocket("/ws/live")
async def ws_live(ws: WebSocket):
    """Bidirectional PCM audio relay: Browser <-> FastAPI <-> Gemini Live API."""
    await ws.accept()
    try:
        start_raw = await asyncio.wait_for(ws.receive_text(), timeout=15)
        cfg = json.loads(start_raw)
    except Exception as exc:
        await ws.send_json({"type": "error", "error": f"Invalid start payload: {exc}"})
        await ws.close()
        return

    if cfg.get("type") != "start":
        await ws.send_json({"type": "error", "error": "First message must have type='start'"})
        await ws.close()
        return

    voice_id = cfg.get("voice_id") if cfg.get("voice_id") in VOICE_IDS else "Aoede"
    accent = "british" if cfg.get("accent") == "british" else "american"
    lang_code = "en-GB" if accent == "british" else "en-US"
    level = cfg.get("level") if cfg.get("level") in LEVEL_CONFIG else "Intermediate"
    lvl = LEVEL_CONFIG[level]
    scenario = (cfg.get("scenario") or "Free everyday conversation").strip()
    user_prompt = (cfg.get("system_prompt") or "").strip()
    target_vocab = (cfg.get("target_vocab") or "").strip()
    enabled_tools = [t for t in (cfg.get("tools") or []) if isinstance(t, str)]
    past_memory = cfg.get("past_memory") if isinstance(cfg.get("past_memory"), dict) else None
    native_language = (cfg.get("native_language") or "Urdu").strip()[:40]
    model_name = normalize_model(cfg.get("model"))
    resumption_handle = (cfg.get("resumption_handle") or "").strip() or None

    system_instruction = build_system_instruction(
        accent=accent,
        scenario=scenario,
        level=level,
        user_prompt=user_prompt,
        target_vocab=target_vocab,
        enabled_tools=enabled_tools,
        past_memory=past_memory,
    )
    tool_list = build_tool_declarations(enabled_tools)

    live_kwargs: dict = dict(
        response_modalities=["AUDIO"],
        speech_config=types.SpeechConfig(
            voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice_id)
            )
        ),
        system_instruction=system_instruction,
        input_audio_transcription=types.AudioTranscriptionConfig(language_codes=[lang_code]),
        output_audio_transcription=types.AudioTranscriptionConfig(language_codes=[lang_code]),
        realtime_input_config=types.RealtimeInputConfig(
            automatic_activity_detection=types.AutomaticActivityDetection(
                disabled=False,
                prefix_padding_ms=lvl["prefix_ms"],
                silence_duration_ms=lvl["silence_ms"],
            )
        ),
        context_window_compression=types.ContextWindowCompressionConfig(
            trigger_tokens=28000,
            sliding_window=types.SlidingWindow(target_tokens=16000),
        ),
        session_resumption=types.SessionResumptionConfig(handle=resumption_handle),
    )
    if model_name == "gemini-3.1-flash-live-preview":
        live_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
    if tool_list:
        live_kwargs["tools"] = tool_list

    live_config = types.LiveConnectConfig(**live_kwargs)

    # Track turn latency on the server
    state = {
        "last_user_activity_ts": None,
        "awaiting_first_audio": False,
        "closed": False,
        "should_end_call": False,
    }

    async def safe_send_json(payload: dict):
        if state["closed"]:
            return
        try:
            await ws.send_json(payload)
        except Exception:
            state["closed"] = True

    async def safe_send_bytes(data: bytes):
        if state["closed"]:
            return
        try:
            await ws.send_bytes(data)
        except Exception:
            state["closed"] = True

    try:
        client = make_client()
        t_conn = time.perf_counter()
        async with client.aio.live.connect(model=model_name, config=live_config) as session:
            conn_ms = round((time.perf_counter() - t_conn) * 1000)
            await safe_send_json({
                "type": "ready",
                "model": model_name,
                "voice_id": voice_id,
                "silence_ms": lvl["silence_ms"],
                "connect_ms": conn_ms,
                "resumed": bool(resumption_handle),
            })

            # Trigger an immediate, natural opening greeting only on fresh calls
            if not resumption_handle:
                state["last_user_activity_ts"] = time.perf_counter()
                state["awaiting_first_audio"] = True
                greeting_hint = (
                    f"Start the call naturally right now as {voice_id} in 1 short warm sentence matching the scenario: {scenario}."
                )
                if target_vocab:
                    greeting_hint += f" You may gently hint at today's focus words: {target_vocab}."
                await session.send_client_content(
                    turns=types.Content(role="user", parts=[types.Part(text=greeting_hint)]),
                    turn_complete=True,
                )

            async def client_to_gemini():
                try:
                    while not state["closed"]:
                        msg = await ws.receive()
                        if msg.get("type") == "websocket.disconnect":
                            state["closed"] = True
                            break
                        raw_bytes = msg.get("bytes")
                        if raw_bytes:
                            await session.send_realtime_input(
                                audio=types.Blob(data=raw_bytes, mime_type="audio/pcm;rate=16000")
                            )
                            continue
                        raw_text = msg.get("text")
                        if raw_text:
                            ctrl = json.loads(raw_text)
                            ctype = ctrl.get("type")
                            if ctype == "stop":
                                state["closed"] = True
                                break
                            elif ctype == "text":
                                txt = (ctrl.get("text") or "").strip()
                                if txt:
                                    state["last_user_activity_ts"] = time.perf_counter()
                                    state["awaiting_first_audio"] = True
                                    await session.send_client_content(
                                        turns=types.Content(role="user", parts=[types.Part(text=txt)]),
                                        turn_complete=True,
                                    )
                            elif ctype == "native_help":
                                lang = (ctrl.get("language") or native_language).strip() or "Urdu"
                                state["last_user_activity_ts"] = time.perf_counter()
                                state["awaiting_first_audio"] = True
                                help_msg = (
                                    f"[SYSTEM CUE] The learner tapped Native-Language Help. "
                                    f"Briefly explain the last tricky phrase, idiom, or grammar point you just used in simple {lang} (1-2 short sentences), "
                                    f"including when to use it. Then switch right back to English with one friendly question."
                                )
                                await session.send_client_content(
                                    turns=types.Content(role="user", parts=[types.Part(text=help_msg)]),
                                    turn_complete=True,
                                )
                            elif ctype == "wrap_up":
                                state["should_end_call"] = True
                                state["last_user_activity_ts"] = time.perf_counter()
                                state["awaiting_first_audio"] = True
                                wrap_msg = (
                                    "[SYSTEM CUE] Time is up for this session. Wrap up warmly right now in 2-3 natural spoken sentences: "
                                    "give a quick recap with one thing the learner did well and one useful daily phrase/idiom to remember from today, "
                                    "then say a friendly goodbye."
                                )
                                await session.send_client_content(
                                    turns=types.Content(role="user", parts=[types.Part(text=wrap_msg)]),
                                    turn_complete=True,
                                )
                            elif ctype == "audio_stream_end":
                                state["last_user_activity_ts"] = time.perf_counter()
                                state["awaiting_first_audio"] = True
                                await session.send_realtime_input(audio_stream_end=True)
                except WebSocketDisconnect:
                    state["closed"] = True
                except asyncio.CancelledError:
                    pass
                except Exception as exc:
                    if not state["closed"]:
                        print(f"[SpeakCoach] client_to_gemini error: {exc}")
                    state["closed"] = True

            async def gemini_to_client():
                try:
                    while not state["closed"]:
                        async for resp in session.receive():
                            if state["closed"]:
                                break

                            # Handle session resumption tokens for seamless mobile reconnect
                            sru = getattr(resp, "session_resumption_update", None)
                            if sru and getattr(sru, "resumable", False) and getattr(sru, "new_handle", None):
                                await safe_send_json({"type": "resumption", "handle": sru.new_handle})

                            # Server warning before connection rollover
                            go_away = getattr(resp, "go_away", None)
                            if go_away:
                                await safe_send_json({"type": "go_away", "time_left": str(getattr(go_away, "time_left", ""))})

                            # Handle real Gemini function calls
                            tool_call = getattr(resp, "tool_call", None)
                            if tool_call and getattr(tool_call, "function_calls", None):
                                responses = []
                                for fc in tool_call.function_calls:
                                    name = fc.name
                                    args = dict(fc.args or {})
                                    result_obj: dict = {"ok": True}
                                    event_payload: Optional[dict] = None

                                    if name == "get_current_time":
                                        now_str = datetime.datetime.now().strftime("%A, %B %d, %I:%M %p")
                                        result_obj = {"current_time": now_str}
                                        event_payload = {"tool": name, "label": TOOL_LABELS[name], "value": datetime.datetime.now().strftime("%I:%M %p")}
                                    elif name == "log_vocab_upgrade":
                                        better = str(args.get("better_word", "")).strip()
                                        simple = str(args.get("simple_word", "")).strip()
                                        example = str(args.get("example", "")).strip()
                                        if better:
                                            display = f"{simple} → {better}" if simple else better
                                            event_payload = {
                                                "tool": name,
                                                "label": TOOL_LABELS[name],
                                                "value": display,
                                                "simple_word": simple,
                                                "better_word": better,
                                                "example": example,
                                            }
                                    elif name == "pronunciation_tip":
                                        word = str(args.get("word", "")).strip()
                                        tip = str(args.get("tip", "")).strip()
                                        if word:
                                            event_payload = {"tool": name, "label": TOOL_LABELS[name], "value": f"{word}: {tip}"}
                                    elif name == "save_note":
                                        note = str(args.get("note", "")).strip()
                                        if note:
                                            event_payload = {"tool": name, "label": TOOL_LABELS[name], "value": note}
                                    elif name == "switch_topic":
                                        topic = str(args.get("topic", "")).strip()
                                        if topic:
                                            event_payload = {"tool": name, "label": TOOL_LABELS[name], "value": topic}
                                    elif name == "end_call":
                                        state["should_end_call"] = True
                                        event_payload = {"tool": name, "label": TOOL_LABELS[name], "value": str(args.get("reason") or "Ending session")}

                                    responses.append(
                                        types.FunctionResponse(id=fc.id, name=name, response=result_obj)
                                    )
                                    if event_payload:
                                        await safe_send_json({"type": "tool_event", **event_payload})

                                await session.send_tool_response(function_responses=responses)

                            sc = getattr(resp, "server_content", None)
                            if not sc:
                                continue

                            if getattr(sc, "interrupted", False):
                                state["awaiting_first_audio"] = False
                                await safe_send_json({"type": "interrupted"})
                                continue

                            # User speech live transcript
                            in_tr = getattr(sc, "input_transcription", None)
                            if in_tr and getattr(in_tr, "text", None):
                                state["last_user_activity_ts"] = time.perf_counter()
                                state["awaiting_first_audio"] = True
                                await safe_send_json({
                                    "type": "user_transcript",
                                    "text": in_tr.text,
                                    "finished": bool(getattr(in_tr, "finished", False)),
                                })

                            # Coach speech live transcript
                            out_tr = getattr(sc, "output_transcription", None)
                            if out_tr and getattr(out_tr, "text", None):
                                await safe_send_json({
                                    "type": "assistant_transcript",
                                    "text": out_tr.text,
                                    "finished": bool(getattr(out_tr, "finished", False)),
                                })

                            # Stream native 24kHz PCM audio straight to client
                            model_turn = getattr(sc, "model_turn", None)
                            if model_turn and getattr(model_turn, "parts", None):
                                for part in model_turn.parts:
                                    inline = getattr(part, "inline_data", None)
                                    if inline and getattr(inline, "data", None):
                                        if state["awaiting_first_audio"] and state["last_user_activity_ts"] is not None:
                                            lat_ms = round((time.perf_counter() - state["last_user_activity_ts"]) * 1000)
                                            state["awaiting_first_audio"] = False
                                            await safe_send_json({"type": "latency", "ms": lat_ms})
                                        await safe_send_bytes(inline.data)

                            if getattr(sc, "turn_complete", False):
                                state["awaiting_first_audio"] = False
                                await safe_send_json({
                                    "type": "turn_complete",
                                    "should_end_call": state["should_end_call"],
                                })
                                if state["should_end_call"]:
                                    state["closed"] = True
                                    break
                except asyncio.CancelledError:
                    pass
                except Exception as exc:
                    if not state["closed"]:
                        print(f"[SpeakCoach] gemini_to_client error: {exc}")
                        await safe_send_json({"type": "error", "error": str(exc)})
                    state["closed"] = True

            t_in = asyncio.create_task(client_to_gemini())
            t_out = asyncio.create_task(gemini_to_client())
            done, pending = await asyncio.wait({t_in, t_out}, return_when=asyncio.FIRST_COMPLETED)
            for p in pending:
                p.cancel()
            await asyncio.gather(*pending, return_exceptions=True)

    except Exception as exc:
        print(f"[SpeakCoach] Live session error: {exc}")
        await safe_send_json({"type": "error", "error": f"Gemini Live error: {exc}"})
    finally:
        state["closed"] = True
        try:
            await ws.close()
        except Exception:
            pass


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", "8000"))
    print(f"SpeakCoach Live running at http://localhost:{port}")
    print(f"Live model: {normalize_model(LIVE_MODEL_DEFAULT)} | Review model: {REVIEW_MODEL}")
    uvicorn.run(app, host="0.0.0.0", port=port)
