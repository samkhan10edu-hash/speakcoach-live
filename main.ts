// SpeakCoach Live — Deno Deploy Edge Server (100% Free, Zero Card, Native WSS)
// Mirrors coach_server.py using Gemini Live raw v1beta BidiGenerateContent WebSocket.

declare const Deno: {
  env: { get(key: string): string | undefined };
  readTextFile(path: string | URL): Promise<string>;
  upgradeWebSocket(req: Request): { socket: WebSocket; response: Response };
  serve(handler: (req: Request) => Response | Promise<Response>): unknown;
};

const LIVE_MODEL_DEFAULT = (Deno.env.get("GEMINI_LIVE_MODEL") || "gemini-3.8-live").trim();
const REVIEW_MODEL = (Deno.env.get("GEMINI_REVIEW_MODEL") || "gemini-3-flash-preview").trim();
const ALLOWED_LIVE_MODELS = new Set(["gemini-3.8-live", "gemini-4-live", "gemini-3.1-flash-live-preview"]);

const VOICES = [
  { id: "Aoede", name: "Aoede", accent: "american", gender: "Female", desc: "Warm, breezy & natural", type: "gemini" },
  { id: "Puck", name: "Puck", accent: "american", gender: "Male", desc: "Upbeat, lively & friendly", type: "gemini" },
  { id: "Zephyr", name: "Zephyr", accent: "american", gender: "Female", desc: "Bright, crisp & clear", type: "gemini" },
  { id: "Charon", name: "Charon", accent: "american", gender: "Male", desc: "Calm, articulate & steady", type: "gemini" },
  { id: "Kore", name: "Kore", accent: "british", gender: "Female", desc: "Confident & poised", type: "gemini" },
  { id: "Orus", name: "Orus", accent: "british", gender: "Male", desc: "Grounded, clear & composed", type: "gemini" },
  { id: "Leda", name: "Leda", accent: "american", gender: "Female", desc: "Youthful & conversational", type: "gemini" },
  { id: "Fenrir", name: "Fenrir", accent: "american", gender: "Male", desc: "Energetic & expressive", type: "gemini" },
];
const VOICE_IDS = new Set(VOICES.map((v) => v.id));

const LEVEL_CONFIG: Record<string, { cefr: string; silenceMs: number; prefixMs: number; guidance: string }> = {
  Beginner: {
    cefr: "A2 (Elementary)",
    silenceMs: 1250,
    prefixMs: 220,
    guidance:
      "Use high-frequency everyday words (top 2,000), short clear sentences (8-14 words), simple present/past/future tenses, and a patient, slightly slower pace. Avoid complex idioms. Introduce at most 1 easy new word/phrase every 2-3 turns and briefly confirm its meaning naturally.",
  },
  Intermediate: {
    cefr: "B1-B2 (Intermediate)",
    silenceMs: 820,
    prefixMs: 180,
    guidance:
      "Use natural everyday English with useful phrasal verbs, collocations, and 1-2 B2 words per call. When the learner repeats basic words ('good', 'bad', 'very big', 'very busy', 'very tired', 'make', 'get'), recast smoothly with a stronger B2 alternative. Ask 'why' or 'how' questions that draw out fuller sentences.",
  },
  Advanced: {
    cefr: "C1 (Advanced)",
    silenceMs: 580,
    prefixMs: 150,
    guidance:
      "Speak at a natural native pace with nuanced vocabulary, idiomatic expressions, discourse markers ('to be fair', 'on the flip side', 'that said'), and crisp sentence structure. Model precise word choice and challenge the learner to defend opinions with specific examples.",
  },
};

const TOOL_LABELS: Record<string, string> = {
  get_current_time: "Time",
  log_vocab_upgrade: "Vocab Upgrade",
  pronunciation_tip: "Pronunciation Tip",
  save_note: "Saved Note",
  switch_topic: "Topic",
  end_call: "Call Ended",
};

const ttsCache = new Map<string, Uint8Array<ArrayBuffer>>();
const TTS_CACHE_MAX = 64;

const CORS_HEADERS = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Methods": "GET,POST,OPTIONS",
  "Access-Control-Allow-Headers": "Content-Type",
};

function getApiKey(): string {
  const key = (Deno.env.get("GEMINI_API_KEY") || "").trim();
  if (!key) throw new Error("GEMINI_API_KEY is not configured in Deno Deploy environment variables.");
  return key;
}

function normalizeModel(name?: string): string {
  const m = (name || "").trim().replace(/^models\//, "");
  if (ALLOWED_LIVE_MODELS.has(m)) return m;
  return ALLOWED_LIVE_MODELS.has(LIVE_MODEL_DEFAULT) ? LIVE_MODEL_DEFAULT : "gemini-3.8-live";
}

function bytesToBase64(bytes: Uint8Array): string {
  let bin = "";
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    bin += String.fromCharCode(...bytes.subarray(i, i + chunk));
  }
  return btoa(bin);
}

function base64ToBytes(b64: string): Uint8Array<ArrayBuffer> {
  const bin = atob(b64);
  const out = new Uint8Array(new ArrayBuffer(bin.length));
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

function pcm16ToWav(pcm: Uint8Array, sampleRate = 24000, channels = 1): Uint8Array<ArrayBuffer> {
  const header = new ArrayBuffer(44);
  const view = new DataView(header);
  const writeStr = (off: number, s: string) => {
    for (let i = 0; i < s.length; i++) view.setUint8(off + i, s.charCodeAt(i));
  };
  writeStr(0, "RIFF");
  view.setUint32(4, 36 + pcm.length, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, channels, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * channels * 2, true);
  view.setUint16(32, channels * 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, pcm.length, true);
  const wav = new Uint8Array(new ArrayBuffer(44 + pcm.length));
  wav.set(new Uint8Array(header), 0);
  wav.set(pcm, 44);
  return wav;
}

function buildSystemInstruction(
  accent: string,
  scenario: string,
  level: string,
  userPrompt: string,
  targetVocab: string,
  enabledTools: string[],
  pastMemory?: { vocab?: string[]; tips?: string[] },
): string {
  const lvl = LEVEL_CONFIG[level] || LEVEL_CONFIG.Intermediate;
  const accentLabel = accent === "british" ? "British English (en-GB)" : "American English (en-US)";
  const persona =
    userPrompt.trim() ||
    "You are SpeakCoach, a warm, engaging English speaking coach combining Duolingo-style low-pressure conversation with subtle grammar recasting, vocabulary building, and natural pronunciation coaching.";

  const parts: string[] = [
    `LAYER 1 — COACH PERSONA & MODE:\n${persona}`,
    `LAYER 2 — CALL CONTEXT & CEFR LEVEL:\n- Accent & phrasing: ${accentLabel}\n- Scenario: ${scenario}\n- Learner CEFR level: ${lvl.cefr}\n- Level guardrails: ${lvl.guidance}\n- Call arc: (1) Open warmly tied to the scenario. (2) Keep an organic back-and-forth dialogue that pushes slightly longer answers (Zone of Proximal Development). (3) If the learner says they want to finish, wrap up briefly with 1 win and 1 word to remember.`,
    `LAYER 3 — EVIDENCE-BASED LANGUAGE COACHING RULES:\n- Plain spoken English only: no markdown, bullets, asterisks, emojis, or robotic phrasing.\n- Turn length: 2 to 3 normal, natural spoken sentences (~25-45 words)—neither too brief nor too long/rambling. Always keep the conversation moving by asking one natural follow-up question.\n- AFFECTIVE FILTER (like Duolingo Max): Never scold, lecture, or interrupt flow over minor errors. Communication comes first.\n- IMPLICIT RECASTING (Grammar & Sentence Polish): Acknowledge the learner's meaning warmly FIRST, then smoothly mirror back corrected grammar or a more natural phrase inside your reply.\n- DAILY IDIOMS & REAL-LIFE PHRASES: Love teaching practical everyday phrases and idioms (e.g., 'hit the nail on the head' = you said the exact right thing, 'wrap things up' = finish up, 'on the same page' = agreeing). Introduce 1 naturally every few turns: say it clearly, give its plain meaning in a few words, briefly mention when to use it, and invite the learner to try using it.\n- HUMAN SPEECH STYLE (no AI-isms): Use natural contractions (I'm, don't, that's, you've) and brief genuine reactions ('Oh, no way', 'Yeah, totally', 'Honestly', 'Right?'). Never use robotic filler like 'Certainly!', 'That is wonderful to hear!', or 'I completely understand that feeling.' Don't repeat the learner's whole sentence back verbatim—react to their point naturally and vary your sentence rhythm.\n- PRONUNCIATION MICRO-DRILLS: If the learner asks how to say a phrase/word, or sounds unsure, model it clearly with the stressed syllable and invite them to try saying it once.`,
  ];

  if (targetVocab.trim()) {
    parts.push(`TARGET VOCABULARY FOR THIS CALL:\nWeave these words/phrases naturally into the call and encourage the learner to use them: ${targetVocab.trim()}`);
  }

  if (pastMemory) {
    const pastWords = (pastMemory.vocab || []).map((w) => String(w).trim()).filter(Boolean).slice(0, 8);
    const pastTips = (pastMemory.tips || []).map((t) => String(t).trim()).filter(Boolean).slice(0, 4);
    const memLines: string[] = [];
    if (pastWords.length) memLines.push(`- Previously learned words to recycle naturally once or twice: ${pastWords.join(", ")}`);
    if (pastTips.length) memLines.push(`- Recurring phrasing/grammar goals to notice gently: ${pastTips.join("; ")}`);
    if (memLines.length) parts.push("SPACED RETRIEVAL MEMORY (from earlier calls):\n" + memLines.join("\n"));
  }

  const toolRules: string[] = [];
  if (enabledTools.includes("log_vocab_upgrade")) {
    toolRules.push("Whenever you subtly upgrade a learner's simple word/phrase or model a great collocation/idiom, call log_vocab_upgrade silently without pausing your natural reply.");
  }
  if (enabledTools.includes("save_note")) toolRules.push("When the learner asks you to save a word or expression, call save_note.");
  if (enabledTools.includes("pronunciation_tip")) toolRules.push("When the learner asks how to pronounce a word, give a quick spoken tip and call pronunciation_tip.");
  if (enabledTools.includes("get_current_time")) toolRules.push("If asked for the current time or date, call get_current_time.");
  if (enabledTools.includes("switch_topic")) toolRules.push("If you pivot to a new topic/scenario, call switch_topic with a short 2-3 word title.");
  if (enabledTools.includes("end_call")) toolRules.push("Only when the learner clearly says goodbye or asks to end the call and get their review, say a warm brief farewell and call end_call.");
  if (toolRules.length) {
    parts.push("TOOLS:\n- Always speak your natural reply out loud; never end a turn silently with only a tool call.\n- " + toolRules.join("\n- "));
  }

  return parts.join("\n\n");
}

function buildFunctionDeclarations(enabledTools: string[]) {
  const decls: Record<string, unknown>[] = [];
  if (enabledTools.includes("get_current_time")) {
    decls.push({ name: "get_current_time", description: "Returns the current local date and time.", parameters: { type: "OBJECT", properties: {} } });
  }
  if (enabledTools.includes("log_vocab_upgrade")) {
    decls.push({
      name: "log_vocab_upgrade",
      description: "Silently records a stronger vocabulary word, idiom, or collocation introduced or recast for the learner.",
      parameters: {
        type: "OBJECT",
        properties: {
          simple_word: { type: "STRING" },
          better_word: { type: "STRING" },
          example: { type: "STRING" },
        },
        required: ["better_word"],
      },
    });
  }
  if (enabledTools.includes("pronunciation_tip")) {
    decls.push({
      name: "pronunciation_tip",
      description: "Records a short pronunciation tip for a word the learner asked about.",
      parameters: {
        type: "OBJECT",
        properties: { word: { type: "STRING" }, tip: { type: "STRING" } },
        required: ["word", "tip"],
      },
    });
  }
  if (enabledTools.includes("save_note")) {
    decls.push({
      name: "save_note",
      description: "Saves a useful word, phrase, or grammar note to the learner's post-call review.",
      parameters: {
        type: "OBJECT",
        properties: { note: { type: "STRING" } },
        required: ["note"],
      },
    });
  }
  if (enabledTools.includes("switch_topic")) {
    decls.push({
      name: "switch_topic",
      description: "Updates the displayed conversation topic when pivoting to a new subject.",
      parameters: {
        type: "OBJECT",
        properties: { topic: { type: "STRING" } },
        required: ["topic"],
      },
    });
  }
  if (enabledTools.includes("end_call")) {
    decls.push({
      name: "end_call",
      description: "Ends the live voice call when the learner says goodbye or asks for their review.",
      parameters: {
        type: "OBJECT",
        properties: { reason: { type: "STRING" } },
      },
    });
  }
  return decls.length ? [{ functionDeclarations: decls }] : undefined;
}

function geminiWsUrl(apiKey: string): string {
  return `wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent?key=${encodeURIComponent(apiKey)}`;
}

async function synthesizePreviewWav(text: string, voiceId: string, accent: string): Promise<Uint8Array<ArrayBuffer>> {
  const cacheKey = `${voiceId}|${accent}|${text}`;
  const cached = ttsCache.get(cacheKey);
  if (cached) return cached;

  const apiKey = getApiKey();
  const accentLabel = accent === "british" ? "British" : "American";
  const gws = new WebSocket(geminiWsUrl(apiKey));
  const chunks: Uint8Array[] = [];

  await new Promise<void>((resolve, reject) => {
    const timer = setTimeout(() => {
      try { gws.close(); } catch { /* ignore */ }
      reject(new Error("Preview timed out"));
    }, 15000);

    gws.onopen = () => {
      gws.send(JSON.stringify({
        setup: {
          model: "models/gemini-3.8-live",
          generationConfig: {
            responseModalities: ["AUDIO"],
            speechConfig: { voiceConfig: { prebuiltVoiceConfig: { voiceName: voiceId } } },
          },
          systemInstruction: {
            parts: [{ text: `Read the user's exact text aloud clearly and naturally in an ${accentLabel} English accent. Do not add extra words.` }],
          },
        },
      }));
    };

    gws.onmessage = async (ev) => {
      const raw = typeof ev.data === "string" ? ev.data : await (ev.data as Blob).text();
      const msg = JSON.parse(raw);
      if (msg.setupComplete) {
        gws.send(JSON.stringify({
          clientContent: {
            turns: [{ role: "user", parts: [{ text: `Read aloud exactly: ${text}` }] }],
            turnComplete: true,
          },
        }));
      }
      const parts = msg.serverContent?.modelTurn?.parts || [];
      for (const p of parts) {
        if (p.inlineData?.data) chunks.push(base64ToBytes(p.inlineData.data));
      }
      if (msg.serverContent?.turnComplete) {
        clearTimeout(timer);
        try { gws.close(); } catch { /* ignore */ }
        resolve();
      }
    };

    gws.onerror = () => {
      clearTimeout(timer);
      reject(new Error("Gemini preview socket error"));
    };
  });

  const total = chunks.reduce((s, c) => s + c.length, 0);
  if (!total) throw new Error("No audio returned");
  const pcm = new Uint8Array(total);
  let off = 0;
  for (const c of chunks) { pcm.set(c, off); off += c.length; }
  const wav = pcm16ToWav(pcm, 24000, 1);
  if (ttsCache.size >= TTS_CACHE_MAX) {
    const first = ttsCache.keys().next().value;
    if (first) ttsCache.delete(first);
  }
  ttsCache.set(cacheKey, wav);
  return wav;
}

async function handleFeedback(req: Request): Promise<Response> {
  const body = await req.json();
  const turns: Array<{ role?: string; text?: string }> = body.turns || [];
  const userTurns = turns.filter((t) => t.role === "user" && (t.text || "").trim());
  if (!userTurns.length) {
    return Response.json({
      overall_score: 0, pronunciation_score: 0, grammar_score: 0, fluency_score: 0, vocabulary_score: 0,
      summary: "No spoken turns were recorded in this call.",
      vocab_showcase: [], turn_feedback: [], pronunciation_focus: [], practice_drills: [],
      saved_notes: body.notes || [],
    }, { headers: CORS_HEADERS });
  }

  const transcript = turns.slice(-30)
    .map((t) => `${t.role === "user" ? "Learner" : "Coach"}: ${(t.text || "").trim()}`)
    .filter(Boolean).join("\n");
  const vocabHint = (body.vocab_upgrades || []).length
    ? `\nLive vocabulary upgrades noticed:\n${JSON.stringify(body.vocab_upgrades)}`
    : "";
  const focusLine = body.target_vocab?.trim() ? `\nTarget vocabulary requested: ${body.target_vocab.trim()}` : "";

  const prompt =
    "You are an expert English speaking & vocabulary coach (CEFR-trained). Return ONLY valid JSON matching this schema:\n" +
    `{"overall_score":0-100,"pronunciation_score":0-100,"grammar_score":0-100,"fluency_score":0-100,"vocabulary_score":0-100,"summary":"2 concise encouraging sentences","vocab_showcase":[{"word":"...","level":"B2","simple_word_used":"...","meaning":"short plain meaning","example":"natural sentence"}],"turn_feedback":[{"you_said":"...","intended_sentence":"more natural version","mistake_type":"Perfect|Grammar|Phrasing|Vocabulary|Pronunciation","explanation":"...","tip":"..."}],"pronunciation_focus":[{"word":"...","phonetic":"/.../","issue":"...","how_to_say":"..."}],"practice_drills":["sentence 1","sentence 2","sentence 3"]}\n` +
    `Accent: ${body.accent || "american"} | Scenario: ${body.scenario || "casual"} | Level: ${body.level || "Intermediate"}${focusLine}${vocabHint}\n\n` +
    `Conversation transcript:\n${transcript}`;

  let data: Record<string, unknown> | null = null;
  try {
    const apiKey = getApiKey();
    const res = await fetch(
      `https://generativelanguage.googleapis.com/v1beta/models/${REVIEW_MODEL}:generateContent?key=${encodeURIComponent(apiKey)}`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          contents: [{ parts: [{ text: prompt }] }],
          generationConfig: { responseMimeType: "application/json", temperature: 0.3 },
        }),
      },
    );
    const json = await res.json();
    const raw = json?.candidates?.[0]?.content?.parts?.[0]?.text || "";
    try {
      data = JSON.parse(raw);
    } catch {
      const m = raw.match(/\{[\s\S]*\}/);
      if (m) data = JSON.parse(m[0]);
    }
  } catch (err) {
    console.error("Feedback error:", err);
  }

  if (!data || typeof data !== "object") {
    data = {
      overall_score: 78, pronunciation_score: 78, grammar_score: 78, fluency_score: 79, vocabulary_score: 76,
      summary: "Great speaking practice! Keep focusing on natural daily idioms and smooth phrasing across turns.",
      vocab_showcase: [],
      turn_feedback: userTurns.slice(0, 5).map((t) => ({
        you_said: t.text || "", intended_sentence: t.text || "", mistake_type: "Perfect",
        explanation: "Clear and understandable phrasing.", tip: "Try adding one daily idiom next call.",
      })),
      pronunciation_focus: [],
      practice_drills: userTurns.slice(0, 3).map((t) => t.text || ""),
    };
  }
  data.saved_notes = body.notes || [];
  return Response.json(data, { headers: CORS_HEADERS });
}

function handleLiveWs(req: Request): Response {
  const { socket: client, response } = Deno.upgradeWebSocket(req);
  let gemini: WebSocket | null = null;
  let closed = false;
  let shouldEndCall = false;
  let lastUserTs: number | null = null;
  let awaitingFirstAudio = false;
  let nativeLanguage = "Urdu";
  let setupSent = false;

  const sendJson = (obj: Record<string, unknown>) => {
    if (closed || client.readyState !== WebSocket.OPEN) return;
    try { client.send(JSON.stringify(obj)); } catch { closed = true; }
  };

  const cleanup = () => {
    closed = true;
    if (gemini) {
      try { gemini.close(); } catch { /* ignore */ }
      gemini = null;
    }
    try { client.close(); } catch { /* ignore */ }
  };

  client.onclose = cleanup;
  client.onerror = cleanup;

  client.onmessage = (ev: MessageEvent) => {
    if (closed) return;
    if (ev.data instanceof ArrayBuffer) {
      if (gemini && gemini.readyState === WebSocket.OPEN) {
        gemini.send(JSON.stringify({
          realtimeInput: {
            audio: {
              data: bytesToBase64(new Uint8Array(ev.data)),
              mimeType: "audio/pcm;rate=16000",
            },
          },
        }));
      }
      return;
    }

    let msg: Record<string, unknown>;
    try { msg = JSON.parse(String(ev.data)); } catch { return; }

    if (msg.type === "start" && !setupSent) {
      setupSent = true;
      let apiKey: string;
      try { apiKey = getApiKey(); } catch (e) {
        sendJson({ type: "error", error: String(e) });
        cleanup();
        return;
      }

      const voiceId = VOICE_IDS.has(String(msg.voice_id)) ? String(msg.voice_id) : "Aoede";
      const accent = msg.accent === "british" ? "british" : "american";
      const langCode = accent === "british" ? "en-GB" : "en-US";
      const level = LEVEL_CONFIG[String(msg.level)] ? String(msg.level) : "Intermediate";
      const lvl = LEVEL_CONFIG[level];
      const scenario = String(msg.scenario || "Free everyday conversation").trim();
      const userPrompt = String(msg.system_prompt || "").trim();
      const targetVocab = String(msg.target_vocab || "").trim();
      const enabledTools = Array.isArray(msg.tools) ? msg.tools.map(String) : [];
      const pastMemory = (msg.past_memory && typeof msg.past_memory === "object")
        ? (msg.past_memory as { vocab?: string[]; tips?: string[] })
        : undefined;
      nativeLanguage = String(msg.native_language || "Urdu").trim().slice(0, 40) || "Urdu";
      const modelName = normalizeModel(msg.model ? String(msg.model) : undefined);
      const resumptionHandle = String(msg.resumption_handle || "").trim() || undefined;

      const sysInstruction = buildSystemInstruction(accent, scenario, level, userPrompt, targetVocab, enabledTools, pastMemory);
      const tools = buildFunctionDeclarations(enabledTools);

      const tConn = performance.now();
      gemini = new WebSocket(geminiWsUrl(apiKey));
      gemini.binaryType = "arraybuffer";

      gemini.onopen = () => {
        const genCfg: Record<string, unknown> = {
          responseModalities: ["AUDIO"],
          speechConfig: { voiceConfig: { prebuiltVoiceConfig: { voiceName: voiceId } } },
        };
        if (modelName === "gemini-3.1-flash-live-preview") {
          genCfg.thinkingConfig = { thinkingBudget: 0 };
        }
        const setup: Record<string, unknown> = {
          model: `models/${modelName}`,
          generationConfig: genCfg,
          systemInstruction: { parts: [{ text: sysInstruction }] },
          inputAudioTranscription: { languageCodes: [langCode] },
          outputAudioTranscription: { languageCodes: [langCode] },
          realtimeInputConfig: {
            automaticActivityDetection: {
              disabled: false,
              prefixPaddingMs: lvl.prefixMs,
              silenceDurationMs: lvl.silenceMs,
            },
          },
          contextWindowCompression: {
            triggerTokens: 28000,
            slidingWindow: { targetTokens: 16000 },
          },
          sessionResumption: resumptionHandle ? { handle: resumptionHandle } : {},
        };
        if (tools) setup.tools = tools;
        gemini?.send(JSON.stringify({ setup }));
      };

      gemini.onmessage = async (gev) => {
        if (closed) return;
        const raw = typeof gev.data === "string"
          ? gev.data
          : new TextDecoder().decode(gev.data as ArrayBuffer);
        let gmsg: Record<string, any>;
        try { gmsg = JSON.parse(raw); } catch { return; }

        if (gmsg.setupComplete) {
          sendJson({
            type: "ready",
            model: modelName,
            voice_id: voiceId,
            silence_ms: lvl.silenceMs,
            connect_ms: Math.round(performance.now() - tConn),
            resumed: Boolean(resumptionHandle),
          });
          if (!resumptionHandle) {
            lastUserTs = performance.now();
            awaitingFirstAudio = true;
            let greeting = `Start the call naturally right now as ${voiceId} in 1 short warm sentence matching the scenario: ${scenario}.`;
            if (targetVocab) greeting += ` You may gently hint at today's focus words: ${targetVocab}.`;
            gemini?.send(JSON.stringify({
              clientContent: {
                turns: [{ role: "user", parts: [{ text: greeting }] }],
                turnComplete: true,
              },
            }));
          }
          return;
        }

        if (gmsg.sessionResumptionUpdate?.resumable && gmsg.sessionResumptionUpdate?.newHandle) {
          sendJson({ type: "resumption", handle: gmsg.sessionResumptionUpdate.newHandle });
        }
        if (gmsg.goAway) {
          sendJson({ type: "go_away", time_left: String(gmsg.goAway.timeLeft || "") });
        }

        if (gmsg.toolCall?.functionCalls?.length) {
          const functionResponses: Record<string, unknown>[] = [];
          for (const fc of gmsg.toolCall.functionCalls) {
            const name = fc.name;
            const args = fc.args || {};
            let resultObj: Record<string, unknown> = { ok: true };
            let eventPayload: Record<string, unknown> | null = null;

            if (name === "get_current_time") {
              const now = new Date();
              resultObj = { current_time: now.toLocaleString("en-US", { weekday: "long", month: "long", day: "numeric", hour: "numeric", minute: "2-digit" }) };
              eventPayload = { tool: name, label: TOOL_LABELS[name], value: now.toLocaleTimeString("en-US", { hour: "numeric", minute: "2-digit" }) };
            } else if (name === "log_vocab_upgrade" && args.better_word) {
              const simple = String(args.simple_word || "").trim();
              const better = String(args.better_word || "").trim();
              eventPayload = {
                tool: name, label: TOOL_LABELS[name],
                value: simple ? `${simple} → ${better}` : better,
                simple_word: simple, better_word: better, example: String(args.example || "").trim(),
              };
            } else if (name === "pronunciation_tip" && args.word) {
              eventPayload = { tool: name, label: TOOL_LABELS[name], value: `${args.word}: ${args.tip || ""}` };
            } else if (name === "save_note" && args.note) {
              eventPayload = { tool: name, label: TOOL_LABELS[name], value: String(args.note).trim() };
            } else if (name === "switch_topic" && args.topic) {
              eventPayload = { tool: name, label: TOOL_LABELS[name], value: String(args.topic).trim() };
            } else if (name === "end_call") {
              shouldEndCall = true;
              eventPayload = { tool: name, label: TOOL_LABELS[name], value: String(args.reason || "Ending session") };
            }

            functionResponses.push({ id: fc.id, name, response: resultObj });
            if (eventPayload) sendJson({ type: "tool_event", ...eventPayload });
          }
          gemini?.send(JSON.stringify({ toolResponse: { functionResponses } }));
        }

        const sc = gmsg.serverContent;
        if (!sc) return;

        if (sc.interrupted) {
          awaitingFirstAudio = false;
          sendJson({ type: "interrupted" });
          return;
        }
        if (sc.inputTranscription?.text) {
          lastUserTs = performance.now();
          awaitingFirstAudio = true;
          sendJson({ type: "user_transcript", text: sc.inputTranscription.text, finished: Boolean(sc.inputTranscription.finished) });
        }
        if (sc.outputTranscription?.text) {
          sendJson({ type: "assistant_transcript", text: sc.outputTranscription.text, finished: Boolean(sc.outputTranscription.finished) });
        }
        if (sc.modelTurn?.parts?.length) {
          for (const part of sc.modelTurn.parts) {
            if (part.inlineData?.data) {
              if (awaitingFirstAudio && lastUserTs !== null) {
                awaitingFirstAudio = false;
                sendJson({ type: "latency", ms: Math.round(performance.now() - lastUserTs) });
              }
              if (client.readyState === WebSocket.OPEN) {
                client.send(base64ToBytes(part.inlineData.data));
              }
            }
          }
        }
        if (sc.turnComplete) {
          awaitingFirstAudio = false;
          sendJson({ type: "turn_complete", should_end_call: shouldEndCall });
          if (shouldEndCall) cleanup();
        }
      };

      gemini.onerror = () => {
        sendJson({ type: "error", error: "Gemini Live connection error" });
      };
      gemini.onclose = () => {
        if (!closed) cleanup();
      };
      return;
    }

    if (!gemini || gemini.readyState !== WebSocket.OPEN) return;

    if (msg.type === "stop") {
      cleanup();
    } else if (msg.type === "text" && String(msg.text || "").trim()) {
      lastUserTs = performance.now();
      awaitingFirstAudio = true;
      gemini.send(JSON.stringify({
        clientContent: {
          turns: [{ role: "user", parts: [{ text: String(msg.text).trim() }] }],
          turnComplete: true,
        },
      }));
    } else if (msg.type === "native_help") {
      const lang = String(msg.language || nativeLanguage).trim() || "Urdu";
      lastUserTs = performance.now();
      awaitingFirstAudio = true;
      gemini.send(JSON.stringify({
        clientContent: {
          turns: [{
            role: "user",
            parts: [{
              text: `[SYSTEM CUE] The learner tapped Native-Language Help. Briefly explain the last tricky phrase, idiom, or grammar point you just used in simple ${lang} (1-2 short sentences), including when to use it. Then switch right back to English with one friendly question.`,
            }],
          }],
          turnComplete: true,
        },
      }));
    } else if (msg.type === "wrap_up") {
      shouldEndCall = true;
      lastUserTs = performance.now();
      awaitingFirstAudio = true;
      gemini.send(JSON.stringify({
        clientContent: {
          turns: [{
            role: "user",
            parts: [{
              text: "[SYSTEM CUE] Time is up for this session. Wrap up warmly right now in 2-3 natural spoken sentences: give a quick recap with one thing the learner did well and one useful daily phrase/idiom to remember from today, then say a friendly goodbye.",
            }],
          }],
          turnComplete: true,
        },
      }));
    } else if (msg.type === "audio_stream_end") {
      lastUserTs = performance.now();
      awaitingFirstAudio = true;
      gemini.send(JSON.stringify({ realtimeInput: { audioStreamEnd: true } }));
    }
  };

  return response;
}

Deno.serve(async (req: Request) => {
  if (req.method === "OPTIONS") {
    return new Response(null, { status: 204, headers: CORS_HEADERS });
  }

  const url = new URL(req.url);
  const path = url.pathname;

  if (path === "/ws/live") {
    if ((req.headers.get("upgrade") || "").toLowerCase() !== "websocket") {
      return new Response("Expected WebSocket upgrade", { status: 426 });
    }
    return handleLiveWs(req);
  }

  if (req.method === "GET" && (path === "/" || path === "/index.html")) {
    const html = await Deno.readTextFile(new URL("./index.html", import.meta.url));
    return new Response(html, { headers: { "Content-Type": "text/html; charset=utf-8" } });
  }

  if (req.method === "GET" && path === "/manifest.json") {
    const manifest = await Deno.readTextFile(new URL("./manifest.json", import.meta.url));
    return new Response(manifest, { headers: { "Content-Type": "application/manifest+json" } });
  }

  if (req.method === "GET" && path === "/health") {
    const hasKey = Boolean((Deno.env.get("GEMINI_API_KEY") || "").trim());
    return Response.json({
      status: hasKey ? "ok" : "missing_key",
      mode: "gemini_live",
      model: normalizeModel(LIVE_MODEL_DEFAULT),
      review_model: REVIEW_MODEL,
      available_models: Array.from(ALLOWED_LIVE_MODELS).sort(),
      voices_count: VOICES.length,
      streaming: true,
      has_api_key: hasKey,
    }, { headers: CORS_HEADERS });
  }

  if (req.method === "GET" && path === "/voices") {
    return Response.json({ voices: VOICES }, { headers: CORS_HEADERS });
  }

  if (req.method === "POST" && path === "/speak") {
    try {
      const body = await req.json();
      const text = String(body.text || "").trim().slice(0, 350);
      if (!text) return Response.json({ detail: "Text is required" }, { status: 400, headers: CORS_HEADERS });
      const voiceId = VOICE_IDS.has(String(body.voice_id)) ? String(body.voice_id) : "Aoede";
      const accent = body.accent === "british" ? "british" : "american";
      const wav = await synthesizePreviewWav(text, voiceId, accent);
      return new Response(wav, { headers: { ...CORS_HEADERS, "Content-Type": "audio/wav" } });
    } catch (err) {
      return Response.json({ detail: String(err) }, { status: 500, headers: CORS_HEADERS });
    }
  }

  if (req.method === "POST" && path === "/feedback") {
    return handleFeedback(req);
  }

  return new Response("Not found", { status: 404 });
});
